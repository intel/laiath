// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp hyper-connection (hc) mix ESIMD kernels vs an f64 CPU oracle (task
//! 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K5, contract C-HC; design doc
//! LAIATH PR #1795, K5-hc_mix.md).
//!
//! Oracle: formula F5 evaluated in f64 on the host. Gates per token:
//!   - residual / xn / mixed / lo: rel-L2 err <= 1e-5 and cosine >= 0.99999;
//!   - inject logits (4 per token, 4*n_embd-long bf16-weight dots): rel-L2 <= 1e-4, cosine >= 0.9999;
//!   - composed chain (init -> attn mix -> fake block -> combine -> ffn mix -> head mix, with the
//!     K4 down/up projections done on the host between the GPU calls): rel-L2 <= 1e-4,
//!     cosine >= 0.9999 against an all-f64 chain.
//!     Plus: NaN guard first, INIT residual bit-equal to the embedding, every bf16 copy bit-equal to the
//!     RNE rounding of the matching f32 output, a sentinel token row past ntok untouched, run-to-run
//!     bit-exact (8 runs, outputs never zeroed between runs), shape / argument guards rc = -4.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test hc_mix_kernel_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::hc_mix::{
    laiath_esimd_hc_combine_norm, laiath_esimd_hc_lowrank_act, laiath_esimd_hc_pre,
    HC_MODE_COMBINE, HC_MODE_INIT, HC_MODE_NORM_ONLY,
};
use std::ptr::{null, null_mut};

const HC: usize = 4;
// qwen4exp (Qwen3.8 flash-next): n_embd 2560, hc low rank 320, f_norm_rms_eps 1e-6.
const N_EMBD: usize = 2560;
const LOW: usize = 320;
const EPS: f32 = 1e-6;
const R2R_RUNS: usize = 8;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
    fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> { (0..n).map(|_| self.unit() * scale).collect() }
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f64 { f32::from_bits((b as u32) << 16) as f64 }
fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

/// Per-row NaN guard + rel-L2 / cosine gates.
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], rows: usize, width: usize, rel_tol: f64, cos_tol: f64) {
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{tag}: {nan} non-finite outputs");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for t in 0..rows {
        let g = &gpu[t * width..(t + 1) * width];
        let r = &refv[t * width..(t + 1) * width];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..width {
            let gi = g[i] as f64;
            e2 += (gi - r[i]) * (gi - r[i]);
            r2 += r[i] * r[i];
            g2 += gi * gi;
            gr += gi * r[i];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= rel_tol, "{tag}: row {t} rel-L2 err {rel:.3e} > {rel_tol:.0e}");
        assert!(cos >= cos_tol, "{tag}: row {t} cosine {cos:.8} < {cos_tol}");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.9}");
}

fn assert_bf16_copy(tag: &str, f: &[f32], b: &[u16]) {
    let bad = f.iter().zip(b).filter(|(x, y)| bf16_bits(**x) != **y).count();
    assert_eq!(bad, 0, "{tag}: {bad} bf16 elements differ from RNE(f32 output)");
}

fn assert_sentinel(tag: &str, v: &[f32], sentinel: f32) {
    assert!(v.iter().all(|x| x.to_bits() == sentinel.to_bits()), "{tag}: wrote past ntok");
}

// ---------------------------------------------------------------- f64 oracle (F5)

/// Residual update in f64. Returns the new residual `[ntok, HC, n]`.
fn ref_combine(mode: i32, res: &[f64], block_out: &[f64], inj_prev: &[f64], ntok: usize, n: usize) -> Vec<f64> {
    let d = HC * n;
    let mut out = vec![0f64; ntok * d];
    for t in 0..ntok {
        for s in 0..HC {
            let w = 2.0 * sigmoid(inj_prev.get(t * HC + s).copied().unwrap_or(0.0) / HC as f64);
            for j in 0..n {
                let i = t * d + s * n + j;
                out[i] = match mode {
                    HC_MODE_INIT => block_out[t * n + j],
                    HC_MODE_COMBINE => res[i] + block_out[t * n + j] * w,
                    _ => res[i],
                };
            }
        }
    }
    out
}

/// Grouped RMSNorm (one RMS per stream) * gamma[4n].
fn ref_norm(res: &[f64], gamma: &[f32], ntok: usize, n: usize) -> Vec<f64> {
    let d = HC * n;
    let mut xn = vec![0f64; ntok * d];
    for t in 0..ntok {
        for s in 0..HC {
            let row = &res[t * d + s * n..t * d + (s + 1) * n];
            let ms = row.iter().map(|x| x * x).sum::<f64>() / n as f64;
            let inv = 1.0 / (ms + EPS as f64).sqrt();
            for j in 0..n {
                xn[t * d + s * n + j] = row[j] * inv * gamma[s * n + j] as f64;
            }
        }
    }
    xn
}

/// inj[t,k] = W_inject[k,:] . xn[t,:] (bf16 weights).
fn ref_inject(xn: &[f64], w: &[u16], ntok: usize, n: usize) -> Vec<f64> {
    let d = HC * n;
    let mut out = vec![0f64; ntok * HC];
    for t in 0..ntok {
        for k in 0..HC {
            out[t * HC + k] = (0..d).map(|i| xn[t * d + i] * bf16_val(w[k * d + i])).sum();
        }
    }
    out
}

/// y[t, r] = sum_c W[r, c] x[t, c] (bf16 weights, `rows x cols`).
fn ref_matvec(w: &[u16], x: &[f64], ntok: usize, rows: usize, cols: usize) -> Vec<f64> {
    let mut y = vec![0f64; ntok * rows];
    for t in 0..ntok {
        for r in 0..rows {
            y[t * rows + r] = (0..cols).map(|c| bf16_val(w[r * cols + c]) * x[t * cols + c]).sum();
        }
    }
    y
}

fn ref_act(lo: &[f64]) -> Vec<f64> {
    lo.iter().map(|v| { let x = v / HC as f64; x * sigmoid(x) }).collect()
}

fn ref_pre(xn: &[f64], gate: &[f64], ntok: usize, n: usize) -> Vec<f64> {
    let d = HC * n;
    let mut m = vec![0f64; ntok * n];
    for t in 0..ntok {
        for j in 0..n {
            let acc: f64 = (0..HC).map(|s| xn[t * d + s * n + j] * sigmoid(gate[t * d + s * n + j])).sum();
            m[t * n + j] = acc / HC as f64;
        }
    }
    m
}

fn to64(v: &[f32]) -> Vec<f64> { v.iter().map(|x| *x as f64).collect() }
fn to32(v: &[f64]) -> Vec<f32> { v.iter().map(|x| *x as f32).collect() }
fn gamma_vec(rng: &mut Rng, n: usize) -> Vec<f32> { (0..HC * n).map(|_| 1.0 + 0.2 * rng.unit()).collect() }
fn bf16_mat(rng: &mut Rng, len: usize, scale: f32) -> Vec<u16> { (0..len).map(|_| bf16_bits(rng.unit() * scale)).collect() }

// ---------------------------------------------------------------- tests

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_combine_norm_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(5);
    let sentinel = f32::from_bits(0x7F80_00A5);
    for &n in &[512usize, 1024, N_EMBD, 4096] {
        let d = HC * n;
        let gamma = gamma_vec(&mut rng, n);
        let w_inj = bf16_mat(&mut rng, HC * d, 0.02);
        let dg = gpu.alloc::<f32>(d).unwrap();
        let dw = gpu.alloc::<u16>(HC * d).unwrap();
        dg.copy_from_host(&gamma).unwrap();
        dw.copy_from_host(&w_inj).unwrap();
        for &ntok in &[1usize, 3, 17, 64] {
            let res0 = rng.f32s(ntok * d, 1.5);
            let blk = rng.f32s(ntok * n, 0.8);
            let inj_prev = rng.f32s(ntok * HC, 6.0);
            let dres = gpu.alloc::<f32>((ntok + 1) * d).unwrap();
            let dblk = gpu.alloc::<f32>(ntok * n).unwrap();
            let dinp = gpu.alloc::<f32>(ntok * HC).unwrap();
            let dxn = gpu.alloc::<f32>((ntok + 1) * d).unwrap();
            let dxb = gpu.alloc::<u16>((ntok + 1) * d).unwrap();
            let dinj = gpu.alloc::<f32>((ntok + 1) * HC).unwrap();
            dblk.copy_from_host(&blk).unwrap();
            dinp.copy_from_host(&inj_prev).unwrap();
            dxn.copy_from_host(&vec![sentinel; (ntok + 1) * d]).unwrap();
            dxb.copy_from_host(&vec![0xA5A5u16; (ntok + 1) * d]).unwrap();
            dinj.copy_from_host(&vec![sentinel; (ntok + 1) * HC]).unwrap();
            let mut res_init = res0.clone();
            res_init.extend(std::iter::repeat_n(sentinel, d));

            for &mode in &[HC_MODE_NORM_ONLY, HC_MODE_COMBINE, HC_MODE_INIT] {
                let tag = format!("combine_norm mode={mode} n={n} ntok={ntok}");
                let run = || {
                    dres.copy_from_host(&res_init).unwrap();
                    let rc = unsafe {
                        laiath_esimd_hc_combine_norm(
                            mode, dres.as_mut_ptr(), dblk.as_ptr(), dinp.as_ptr(), dg.as_ptr(),
                            dw.as_ptr(), dxn.as_mut_ptr(), dxb.as_mut_ptr(), dinj.as_mut_ptr(),
                            ntok as i32, HC as i32, n as i32, EPS)
                    };
                    assert_eq!(rc, 0, "{tag}: rc");
                    let mut r = vec![0f32; (ntok + 1) * d];
                    let mut x = vec![0f32; (ntok + 1) * d];
                    let mut xb = vec![0u16; (ntok + 1) * d];
                    let mut j = vec![0f32; (ntok + 1) * HC];
                    dres.copy_to_host(&mut r).unwrap();
                    dxn.copy_to_host(&mut x).unwrap();
                    dxb.copy_to_host(&mut xb).unwrap();
                    dinj.copy_to_host(&mut j).unwrap();
                    (r, x, xb, j)
                };
                let (r, x, xb, j) = run();
                assert_sentinel(&format!("{tag} res"), &r[ntok * d..], sentinel);
                assert_sentinel(&format!("{tag} xn"), &x[ntok * d..], sentinel);
                assert!(xb[ntok * d..].iter().all(|v| *v == 0xA5A5), "{tag} xn_bf16: wrote past ntok");
                assert_sentinel(&format!("{tag} inj"), &j[ntok * HC..], sentinel);

                let rres = ref_combine(mode, &to64(&res0), &to64(&blk), &to64(&inj_prev), ntok, n);
                if mode == HC_MODE_INIT {
                    for t in 0..ntok {
                        for s in 0..HC {
                            assert_eq!(f32_bytes(&r[t * d + s * n..t * d + (s + 1) * n]),
                                       f32_bytes(&blk[t * n..(t + 1) * n]), "{tag}: INIT not bit-equal");
                        }
                    }
                } else if mode == HC_MODE_NORM_ONLY {
                    assert_eq!(f32_bytes(&r[..ntok * d]), f32_bytes(&res0), "{tag}: NORM_ONLY wrote res");
                } else {
                    check_rows(&format!("{tag} res"), &r[..ntok * d], &rres, ntok * HC, n, 1e-5, 0.99999);
                }
                let rxn = ref_norm(&rres, &gamma, ntok, n);
                check_rows(&format!("{tag} xn"), &x[..ntok * d], &rxn, ntok * HC, n, 1e-5, 0.99999);
                assert_bf16_copy(&format!("{tag} xn_bf16"), &x[..ntok * d], &xb[..ntok * d]);
                let rinj = ref_inject(&rxn, &w_inj, ntok, n);
                check_rows(&format!("{tag} inj"), &j[..ntok * HC], &rinj, ntok, HC, 1e-4, 0.9999);

                r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                    let (r, x, xb, j) = run();
                    let mut b = f32_bytes(&r);
                    b.extend(f32_bytes(&x));
                    b.extend(xb.iter().flat_map(|v| v.to_le_bytes()));
                    b.extend(f32_bytes(&j));
                    b
                });
            }

            // Optional-output paths: combine without norm (layer-1 PLE prelude), norm without inject
            // (head), f32-only / bf16-only xn.
            dres.copy_from_host(&res_init).unwrap();
            let rc = unsafe {
                laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, dres.as_mut_ptr(), dblk.as_ptr(), dinp.as_ptr(),
                    null(), null(), null_mut(), null_mut(), null_mut(), ntok as i32, HC as i32, n as i32, EPS)
            };
            assert_eq!(rc, 0, "combine-only rc");
            let mut r = vec![0f32; (ntok + 1) * d];
            dres.copy_to_host(&mut r).unwrap();
            let rres = ref_combine(HC_MODE_COMBINE, &to64(&res0), &to64(&blk), &to64(&inj_prev), ntok, n);
            check_rows(&format!("combine-only n={n} ntok={ntok} res"), &r[..ntok * d], &rres, ntok * HC, n, 1e-5, 0.99999);
            assert_sentinel("combine-only res", &r[ntok * d..], sentinel);

            dres.copy_from_host(&res_init).unwrap();
            let dxb2 = gpu.alloc::<u16>(ntok * d).unwrap();
            let rc = unsafe {
                laiath_esimd_hc_combine_norm(HC_MODE_NORM_ONLY, dres.as_mut_ptr(), null(), null(),
                    dg.as_ptr(), null(), null_mut(), dxb2.as_mut_ptr(), null_mut(), ntok as i32, HC as i32, n as i32, EPS)
            };
            assert_eq!(rc, 0, "norm-only bf16-only rc");
            let mut xb2 = vec![0u16; ntok * d];
            dxb2.copy_to_host(&mut xb2).unwrap();
            let rxn = ref_norm(&to64(&res0), &gamma, ntok, n);
            let xb2f: Vec<f32> = xb2.iter().map(|b| bf16_val(*b) as f32).collect();
            check_rows(&format!("norm-only bf16 n={n} ntok={ntok} xn"), &xb2f, &rxn, ntok * HC, n, 4e-3, 0.9999);
        }
    }

    // Shape / argument guards.
    let dd = gpu.alloc::<f32>(4 * 4096 * 2).unwrap();
    let p = dd.as_mut_ptr();
    let call = |mode: i32, blk: *const f32, inj: *const f32, g: *const f32, w: *const u16, io: *mut f32, hc: i32, n: i32| unsafe {
        laiath_esimd_hc_combine_norm(mode, p, blk, inj, g, w, p, null_mut(), io, 1, hc, n, EPS)
    };
    let pc = p as *const f32;
    let pw = p as *const u16;
    let rcs = [
        call(HC_MODE_NORM_ONLY, null(), null(), pc, null(), null_mut(), 4, 2600),  // n % 512
        call(HC_MODE_NORM_ONLY, null(), null(), pc, null(), null_mut(), 4, 4608),  // NCH 9
        call(HC_MODE_NORM_ONLY, null(), null(), pc, null(), null_mut(), 3, 2560),  // hc != 4
        call(5, pc, pc, pc, null(), null_mut(), 4, 2560),                          // bad mode
        call(HC_MODE_NORM_ONLY, null(), null(), null(), pw, p, 4, 2560),           // inject w/o gamma
        call(HC_MODE_NORM_ONLY, null(), null(), pc, pw, null_mut(), 4, 2560),      // inject w/o inj_out
        call(HC_MODE_COMBINE, pc, null(), pc, null(), null_mut(), 4, 2560),        // combine w/o inj_prev
        call(HC_MODE_INIT, null(), null(), pc, null(), null_mut(), 4, 2560),       // init w/o block_out
    ];
    assert_eq!(rcs, [-4; 8], "combine_norm guard rcs");
    println!("*** PASS hc combine_norm ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_lowrank_act_and_pre_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(11);
    let sentinel = f32::from_bits(0x7F80_00A5);
    // act: decode / prefill sizes plus tails that hit the scalar remainder path.
    for &n in &[LOW, 3 * LOW, 64 * LOW, 37, 321, 4000] {
        let lo = rng.f32s(n, 12.0);
        let dlo = gpu.alloc::<f32>(n + 64).unwrap();
        let dlb = gpu.alloc::<u16>(n + 64).unwrap();
        let mut init = lo.clone();
        init.extend(std::iter::repeat_n(sentinel, 64));
        dlb.copy_from_host(&vec![0xA5A5u16; n + 64]).unwrap();
        let run = || {
            dlo.copy_from_host(&init).unwrap();
            let rc = unsafe { laiath_esimd_hc_lowrank_act(dlo.as_mut_ptr(), dlb.as_mut_ptr(), n as i32, HC as i32) };
            assert_eq!(rc, 0, "act rc");
            let mut a = vec![0f32; n + 64];
            let mut b = vec![0u16; n + 64];
            dlo.copy_to_host(&mut a).unwrap();
            dlb.copy_to_host(&mut b).unwrap();
            (a, b)
        };
        let (a, b) = run();
        assert_sentinel("act lo", &a[n..], sentinel);
        assert!(b[n..].iter().all(|v| *v == 0xA5A5), "act lo_bf16 wrote past n");
        check_rows(&format!("act n={n}"), &a[..n], &ref_act(&to64(&lo)), 1, n, 1e-5, 0.99999);
        assert_bf16_copy(&format!("act n={n} bf16"), &a[..n], &b[..n]);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let (a, b) = run();
            let mut v = f32_bytes(&a);
            v.extend(b.iter().flat_map(|x| x.to_le_bytes()));
            v
        });
    }
    // pre (stream collapse).
    for &n in &[64usize, 512, N_EMBD] {
        let d = HC * n;
        for &ntok in &[1usize, 3, 17, 64] {
            let xn = rng.f32s(ntok * d, 2.0);
            let gate = rng.f32s(ntok * d, 5.0);
            let dx = gpu.alloc::<f32>(ntok * d).unwrap();
            let dgt = gpu.alloc::<f32>(ntok * d).unwrap();
            let dm = gpu.alloc::<f32>((ntok + 1) * n).unwrap();
            let dmb = gpu.alloc::<u16>((ntok + 1) * n).unwrap();
            dx.copy_from_host(&xn).unwrap();
            dgt.copy_from_host(&gate).unwrap();
            dm.copy_from_host(&vec![sentinel; (ntok + 1) * n]).unwrap();
            dmb.copy_from_host(&vec![0xA5A5u16; (ntok + 1) * n]).unwrap();
            let run = || {
                let rc = unsafe { laiath_esimd_hc_pre(dx.as_ptr(), dgt.as_ptr(), dm.as_mut_ptr(), dmb.as_mut_ptr(), ntok as i32, HC as i32, n as i32) };
                assert_eq!(rc, 0, "pre rc");
                let mut a = vec![0f32; (ntok + 1) * n];
                let mut b = vec![0u16; (ntok + 1) * n];
                dm.copy_to_host(&mut a).unwrap();
                dmb.copy_to_host(&mut b).unwrap();
                (a, b)
            };
            let (a, b) = run();
            let tag = format!("pre n={n} ntok={ntok}");
            assert_sentinel(&tag, &a[ntok * n..], sentinel);
            assert!(b[ntok * n..].iter().all(|v| *v == 0xA5A5), "{tag} bf16 wrote past ntok");
            check_rows(&tag, &a[..ntok * n], &ref_pre(&to64(&xn), &to64(&gate), ntok, n), ntok, n, 1e-5, 0.99999);
            assert_bf16_copy(&format!("{tag} bf16"), &a[..ntok * n], &b[..ntok * n]);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let (a, b) = run();
                let mut v = f32_bytes(&a);
                v.extend(b.iter().flat_map(|x| x.to_le_bytes()));
                v
            });
        }
    }
    // Guards.
    let dd = gpu.alloc::<f32>(1024).unwrap();
    let (pc, pm) = (dd.as_ptr(), dd.as_mut_ptr());
    let rcs = [
        unsafe { laiath_esimd_hc_lowrank_act(pm, null_mut(), 64, 0) },
        unsafe { laiath_esimd_hc_lowrank_act(null_mut(), null_mut(), 64, 4) },
        unsafe { laiath_esimd_hc_pre(pc, pc, pm, null_mut(), 1, 4, 100) },
        unsafe { laiath_esimd_hc_pre(pc, pc, pm, null_mut(), 1, 3, 64) },
        unsafe { laiath_esimd_hc_pre(pc, pc, null_mut(), null_mut(), 1, 4, 64) },
    ];
    assert_eq!(rcs, [-4; 5], "act / pre guard rcs");
    println!("*** PASS hc lowrank_act + pre ***");
}

/// Composed decode / prefill chain of C-HC: layer-0 init + attn mix, fake attention block, combine
/// + ffn mix, fake MoE block, combine + head mix (no inject). The K4 projections run on the host
/// (f64 on the GPU-produced activations, cast to f32), so this checks the composition order and
/// the buffer contract, not K4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_composed_chain_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(23);
    let n = N_EMBD;
    let d = HC * n;
    // Three mixes: attn (with inject), ffn (with inject), head (no inject).
    let gammas: Vec<Vec<f32>> = (0..3).map(|_| gamma_vec(&mut rng, n)).collect();
    let w_inj: Vec<Vec<u16>> = (0..2).map(|_| bf16_mat(&mut rng, HC * d, 0.02)).collect();
    let w_down: Vec<Vec<u16>> = (0..3).map(|_| bf16_mat(&mut rng, LOW * d, 0.02)).collect();
    let w_up: Vec<Vec<u16>> = (0..3).map(|_| bf16_mat(&mut rng, d * LOW, 0.1)).collect();
    let fake_block = |m: &[f64]| -> Vec<f64> { m.iter().map(|v| (v * 1.3).tanh() * 0.7).collect() };

    for &ntok in &[1usize, 3, 17] {
        let emb = rng.f32s(ntok * n, 1.0);
        // ---------------- f64 reference chain
        let mut rres = ref_combine(HC_MODE_INIT, &[], &to64(&emb), &[], ntok, n);
        let mut rinj = vec![0f64; ntok * HC];
        let mut rmixed = Vec::new();
        for mix in 0..3 {
            let xn = ref_norm(&rres, &gammas[mix], ntok, n);
            if mix < 2 { rinj = ref_inject(&xn, &w_inj[mix], ntok, n); }
            let lo = ref_act(&ref_matvec(&w_down[mix], &xn, ntok, LOW, d));
            let gate = ref_matvec(&w_up[mix], &lo, ntok, d, LOW);
            rmixed = ref_pre(&xn, &gate, ntok, n);
            if mix < 2 {
                let blk = fake_block(&rmixed);
                rres = ref_combine(HC_MODE_COMBINE, &rres, &blk, &rinj, ntok, n);
            }
        }
        // ---------------- GPU chain
        let dres = gpu.alloc::<f32>(ntok * d).unwrap();
        let dblk = gpu.alloc::<f32>(ntok * n).unwrap();
        let dinj = [gpu.alloc::<f32>(ntok * HC).unwrap(), gpu.alloc::<f32>(ntok * HC).unwrap()];
        let dxn = gpu.alloc::<f32>(ntok * d).unwrap();
        let dlo = gpu.alloc::<f32>(ntok * LOW).unwrap();
        let dgate = gpu.alloc::<f32>(ntok * d).unwrap();
        let dmix = gpu.alloc::<f32>(ntok * n).unwrap();
        let dg: Vec<_> = gammas.iter().map(|g| { let b = gpu.alloc::<f32>(d).unwrap(); b.copy_from_host(g).unwrap(); b }).collect();
        let dw: Vec<_> = w_inj.iter().map(|w| { let b = gpu.alloc::<u16>(HC * d).unwrap(); b.copy_from_host(w).unwrap(); b }).collect();
        let run = || -> Vec<f32> {
            dblk.copy_from_host(&emb).unwrap();
            let mut mode = HC_MODE_INIT;
            let mut mixed = vec![0f32; ntok * n];
            for mix in 0..3 {
                // inj ping-pong: mix k writes dinj[k % 2], the following combine reads it.
                let (inj_prev, inj_out) = (&dinj[(mix + 1) % 2], &dinj[mix % 2]);
                let (w, io) = if mix < 2 { (dw[mix].as_ptr(), inj_out.as_mut_ptr()) } else { (null(), null_mut()) };
                let rc = unsafe {
                    laiath_esimd_hc_combine_norm(mode, dres.as_mut_ptr(), dblk.as_ptr(), inj_prev.as_ptr(),
                        dg[mix].as_ptr(), w, dxn.as_mut_ptr(), null_mut(), io, ntok as i32, HC as i32, n as i32, EPS)
                };
                assert_eq!(rc, 0, "chain combine_norm rc");
                let mut xn = vec![0f32; ntok * d];
                dxn.copy_to_host(&mut xn).unwrap();
                dlo.copy_from_host(&to32(&ref_matvec(&w_down[mix], &to64(&xn), ntok, LOW, d))).unwrap();
                let rc = unsafe { laiath_esimd_hc_lowrank_act(dlo.as_mut_ptr(), null_mut(), (ntok * LOW) as i32, HC as i32) };
                assert_eq!(rc, 0, "chain act rc");
                let mut lo = vec![0f32; ntok * LOW];
                dlo.copy_to_host(&mut lo).unwrap();
                dgate.copy_from_host(&to32(&ref_matvec(&w_up[mix], &to64(&lo), ntok, d, LOW))).unwrap();
                let rc = unsafe { laiath_esimd_hc_pre(dxn.as_ptr(), dgate.as_ptr(), dmix.as_mut_ptr(), null_mut(), ntok as i32, HC as i32, n as i32) };
                assert_eq!(rc, 0, "chain pre rc");
                dmix.copy_to_host(&mut mixed).unwrap();
                if mix < 2 {
                    dblk.copy_from_host(&to32(&fake_block(&to64(&mixed)))).unwrap();
                    mode = HC_MODE_COMBINE;
                }
            }
            mixed
        };
        let mixed = run();
        check_rows(&format!("chain ntok={ntok} head mixed"), &mixed, &rmixed, ntok, n, 1e-4, 0.9999);
        r2r_util::assert_r2r_bitexact(2, || f32_bytes(&run()));
    }
    println!("*** PASS hc composed chain ***");
}

// ---------------------------------------------------------------- WP-S1q27d (KH1-A) vs the frozen 8501c8f34 body
//
// Task 12-11-qwen38-flash-iq2-mtp, plan.md 34.15.4 C-KH1A + 34.15.6 (a)/(c); design doc
// .laiath/tasks/12-11-qwen38-flash-iq2-mtp/kd/KH1A-hc-combine-norm.md. The `_ref8501` entries are a verbatim copy
// of the 8501c8f34 kernel (U0 cmp-checks it), test-only: declared here and nowhere else.

unsafe extern "C" {
    fn laiath_esimd_hc_combine_norm_rms_ref8501(
        mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
        w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16, inj_out: *mut f32, rms_out: *mut f32,
        ntok: i32, hc: i32, n_embd: i32, eps: f32,
    ) -> i32;
    fn laiath_esimd_hc_combine_norm_ref8501(
        mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
        w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16, inj_out: *mut f32, ntok: i32, hc: i32,
        n_embd: i32, eps: f32,
    ) -> i32;
}

/// Mixed-exponent values: mantissa in [0.5, 1.5) * sign, exponent uniform in [lo, hi] (span >= 2^8).
fn mixed_exp(rng: &mut Rng, n: usize, lo: i32, hi: i32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let m = 1.0 + 0.5 * rng.unit();
            let e = lo + (rng.next() % (hi - lo + 1) as u64) as i32;
            let sgn = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
            sgn * m * 2f32.powi(e)
        })
        .collect()
}

/// One arm's device buffers: res in/out and the four outputs, each `ntok + 1` rows (the last row a sentinel).
struct KhBufs {
    res: laiath_kernels::gpu::DeviceBuffer<f32>,
    xn: laiath_kernels::gpu::DeviceBuffer<f32>,
    xb: laiath_kernels::gpu::DeviceBuffer<u16>,
    inj: laiath_kernels::gpu::DeviceBuffer<f32>,
    rms: laiath_kernels::gpu::DeviceBuffer<f32>,
}

impl KhBufs {
    fn new(gpu: &GpuDevice, ntok: usize, d: usize) -> Self {
        let rows = ntok + 1;
        let b = KhBufs {
            res: gpu.alloc::<f32>(rows * d).unwrap(),
            xn: gpu.alloc::<f32>(rows * d).unwrap(),
            xb: gpu.alloc::<u16>(rows * d).unwrap(),
            inj: gpu.alloc::<f32>(rows * HC).unwrap(),
            rms: gpu.alloc::<f32>(rows * HC).unwrap(),
        };
        let s = f32::from_bits(0x7F80_00A5);
        b.xn.copy_from_host(&vec![s; rows * d]).unwrap();
        b.xb.copy_from_host(&vec![0xA5A5u16; rows * d]).unwrap();
        b.inj.copy_from_host(&vec![s; rows * HC]).unwrap();
        b.rms.copy_from_host(&vec![s; rows * HC]).unwrap();
        b
    }
    /// res, xn, xn_bf16, inj, rms as one byte vector.
    fn bytes(&self, gpu: &GpuDevice) -> Vec<u8> {
        gpu.sync();
        let mut out = Vec::new();
        let mut f = vec![0f32; self.res.len()];
        self.res.copy_to_host(&mut f).unwrap();
        out.extend(f32_bytes(&f));
        self.xn.copy_to_host(&mut f).unwrap();
        out.extend(f32_bytes(&f));
        let mut h = vec![0u16; self.xb.len()];
        self.xb.copy_to_host(&mut h).unwrap();
        out.extend(h.iter().flat_map(|v| v.to_le_bytes()));
        let mut g = vec![0f32; self.inj.len()];
        self.inj.copy_to_host(&mut g).unwrap();
        out.extend(f32_bytes(&g));
        self.rms.copy_to_host(&mut g).unwrap();
        out.extend(f32_bytes(&g));
        out
    }
}

// option mask bits (the `opts=` field of the KH1A-BITS lines)
const O_GAMMA: u32 = 1;
const O_WINJ: u32 = 2;
const O_XN: u32 = 4;
const O_XB: u32 = 8;
const O_INJ: u32 = 16;
const O_RMS: u32 = 32;

fn kh_mask_valid(m: u32) -> bool {
    let g = m & O_GAMMA != 0;
    !((m & O_WINJ != 0 && (!g || m & O_INJ == 0)) || (m & O_RMS != 0 && !g))
}

#[derive(Clone, Copy, PartialEq)]
enum KhArm {
    New,
    Ref,
}

/// One call of `arm`. The `_rms` entry is used whenever rms_out is requested (as the engine does), else the plain
/// entry, so both public entries (and both ref entries) are exercised.
#[allow(clippy::too_many_arguments)]
unsafe fn kh_call(arm: KhArm, mode: i32, mask: u32, b: &KhBufs, blk: *const f32, inp: *const f32, g: *const f32,
                  w: *const u16, ntok: usize, n: usize) -> i32 {
    let gp = if mask & O_GAMMA != 0 { g } else { null() };
    let wp = if mask & O_WINJ != 0 { w } else { null() };
    let xn = if mask & O_XN != 0 { b.xn.as_mut_ptr() } else { null_mut() };
    let xb = if mask & O_XB != 0 { b.xb.as_mut_ptr() } else { null_mut() };
    let io = if mask & O_INJ != 0 { b.inj.as_mut_ptr() } else { null_mut() };
    let rms = if mask & O_RMS != 0 { b.rms.as_mut_ptr() } else { null_mut() };
    let blk = if mode == HC_MODE_NORM_ONLY { null() } else { blk };
    let (t, h, e) = (ntok as i32, HC as i32, n as i32);
    unsafe {
        match (arm, mask & O_RMS != 0) {
            (KhArm::New, true) => laiath_kernels::hc_mix::laiath_esimd_hc_combine_norm_rms(
                mode, b.res.as_mut_ptr(), blk, inp, gp, wp, xn, xb, io, rms, t, h, e, EPS),
            (KhArm::New, false) => laiath_esimd_hc_combine_norm(mode, b.res.as_mut_ptr(), blk, inp, gp, wp, xn, xb, io, t, h, e, EPS),
            (KhArm::Ref, true) => laiath_esimd_hc_combine_norm_rms_ref8501(
                mode, b.res.as_mut_ptr(), blk, inp, gp, wp, xn, xb, io, rms, t, h, e, EPS),
            (KhArm::Ref, false) => laiath_esimd_hc_combine_norm_ref8501(mode, b.res.as_mut_ptr(), blk, inp, gp, wp, xn, xb, io, t, h, e, EPS),
        }
    }
}

/// U1 (C-KH1A): NCH 4 and 5 x every mode x option mask x ntok {1..5, 2048}: res, xn_f32, xn_bf16, inj_out and
/// rms_out bitwise equal to the frozen `_ref8501` entries (including the untouched sentinel row past ntok).
/// ntok 1..5, 8, 9 (both sides of the KS = 4 limit) run every valid mask; ntok 2048 runs four masks in which every option is once present and once
/// absent. Negative control per (NCH, mode): one input element the mode reads moved by +1 ULP in the ref arm's
/// input gives >= 1 differing output bit. R2R: at ntok 3, 9 and 2048 the new arm run twice (outputs never
/// re-poisoned) is bit-exact.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_combine_norm_bits_eq_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0x27d);
    let small_masks: Vec<u32> = (0..64u32).filter(|m| kh_mask_valid(*m)).collect();
    let big_masks: [u32; 4] = [
        O_GAMMA | O_WINJ | O_XN | O_XB | O_INJ | O_RMS, // all on
        0,                                              // combine / init only (no gamma)
        O_GAMMA | O_XB,                                 // bf16 xn only
        O_GAMMA | O_WINJ | O_INJ | O_RMS | O_XN,        // no bf16
    ];
    for &m in &big_masks {
        assert!(kh_mask_valid(m));
    }
    let mut lines = 0usize;
    let mut expected = 0usize;
    let mut negs = 0usize;
    for &n in &[2048usize, N_EMBD] {
        let nch = n / 512;
        let d = HC * n;
        let gamma: Vec<f32> = mixed_exp(&mut rng, d, -4, 4).iter().map(|v| v.abs()).collect();
        let w_inj: Vec<u16> = mixed_exp(&mut rng, HC * d, -12, -3).iter().map(|v| bf16_bits(*v)).collect();
        let dg = gpu.alloc::<f32>(d).unwrap();
        let dw = gpu.alloc::<u16>(HC * d).unwrap();
        dg.copy_from_host(&gamma).unwrap();
        dw.copy_from_host(&w_inj).unwrap();
        for &ntok in &[1usize, 2, 3, 4, 5, 8, 9, 2048] {
            let masks: Vec<u32> = if ntok == 2048 { big_masks.to_vec() } else { small_masks.clone() };
            let res0 = mixed_exp(&mut rng, ntok * d, -5, 5);
            let blk = mixed_exp(&mut rng, ntok * n, -5, 4);
            let inj_prev = mixed_exp(&mut rng, ntok * HC, -3, 3);
            let mut res_init = res0.clone();
            res_init.extend(std::iter::repeat_n(f32::from_bits(0x7F80_00A5), d));
            let dblk = gpu.alloc::<f32>(ntok * n).unwrap();
            let dinp = gpu.alloc::<f32>(ntok * HC).unwrap();
            dblk.copy_from_host(&blk).unwrap();
            dinp.copy_from_host(&inj_prev).unwrap();
            let bn = KhBufs::new(&gpu, ntok, d);
            let br = KhBufs::new(&gpu, ntok, d);
            for &mode in &[HC_MODE_NORM_ONLY, HC_MODE_COMBINE, HC_MODE_INIT] {
                for &mask in &masks {
                    expected += 1;
                    let run = |arm: KhArm, b: &KhBufs| -> Vec<u8> {
                        b.res.copy_from_host(&res_init).unwrap();
                        let rc = unsafe { kh_call(arm, mode, mask, b, dblk.as_ptr(), dinp.as_ptr(), dg.as_ptr(), dw.as_ptr(), ntok, n) };
                        assert_eq!(rc, 0, "rc nch={nch} mode={mode} opts={mask} ntok={ntok}");
                        b.bytes(&gpu)
                    };
                    let want = run(KhArm::Ref, &br);
                    let got = run(KhArm::New, &bn);
                    let ndiff = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    if ntok == 3 || ntok == 9 || ntok == 2048 {
                        let again = run(KhArm::New, &bn);
                        assert!(again == got, "R2R nch={nch} mode={mode} opts={mask} ntok={ntok}");
                    }
                    println!("KH1A-BITS nch={nch} mode={mode} opts={mask} ntok={ntok} equal={}", (ndiff == 0) as u8);
                    assert_eq!(ndiff, 0, "KH1A bits differ: nch={nch} mode={mode} opts={mask} ntok={ntok} ndiff_bytes={ndiff}");
                    lines += 1;
                }
                // negative control: +1 ULP on one element the mode reads, ref arm input only, all-on mask
                if ntok == 3 {
                    let mask = big_masks[0];
                    let run_with = |arm: KhArm, b: &KhBufs, r: &[f32], bo: &[f32]| -> Vec<u8> {
                        b.res.copy_from_host(r).unwrap();
                        dblk.copy_from_host(bo).unwrap();
                        let rc = unsafe { kh_call(arm, mode, mask, b, dblk.as_ptr(), dinp.as_ptr(), dg.as_ptr(), dw.as_ptr(), ntok, n) };
                        assert_eq!(rc, 0, "negctrl rc");
                        b.bytes(&gpu)
                    };
                    let (mut r1, mut b1) = (res_init.clone(), blk.clone());
                    if mode == HC_MODE_NORM_ONLY {
                        let i = (ntok - 1) * d + 2 * n + 777;
                        r1[i] = f32::from_bits(r1[i].to_bits() + 1);
                    } else {
                        let i = (ntok - 1) * n + 777;
                        b1[i] = f32::from_bits(b1[i].to_bits() + 1);
                    }
                    let pert = run_with(KhArm::Ref, &br, &r1, &b1);
                    let base = run_with(KhArm::New, &bn, &res_init, &blk);
                    let nbits: u32 = pert.iter().zip(&base).map(|(a, b)| (a ^ b).count_ones()).sum();
                    println!("KH1A-NEGCTRL nch={nch} mode={mode} ntok={ntok} differing_bits={nbits}");
                    assert!(nbits >= 1, "negative control: +1 ULP gave no differing bit (nch={nch} mode={mode})");
                    // restore output parity: the outputs the next masks leave unwritten must match again
                    dblk.copy_from_host(&blk).unwrap();
                    let _ = run_with(KhArm::Ref, &br, &res_init, &blk);
                    negs += 1;
                }
            }
        }
    }
    println!("KH1A-BITS-SUMMARY lines={lines} expected={expected} negctrl={negs}");
    assert_eq!(lines, expected, "a missing KH1A-BITS line is a FAIL");
    assert_eq!(negs, 6, "negative controls");
    println!("*** PASS hc_combine_norm_bits_eq_ref ***");
}

/// U1b (34.15.6 (c) spread rule): new vs `_ref8501` per-call device time in the same run, NCH 4 and 5, ntok 1..5,
/// 8, 9 (the KS = 4 limit) and 2048, at the engine's verify config (COMBINE, xn_f32 + inj_out; gamma and W_inject cold: distinct copies
/// whose footprint is >= 96 MB per sweep, as the WP-S1q27a kbench). Method (C-KBENCH): T(blocker + N calls) -
/// T(blocker) on the in-order queue, so host submit is hidden; 5 repeats per arm, arms interleaved;
/// us = median, spread_us = max - min. Asserts new us <= ref us + max(spread_new, spread_ref, 3% of ref us): the
/// relative floor absorbs run-to-run drift at the bandwidth-bound ntok = 2048 point, where both bodies take about
/// the same time (one run measured a spread of 1.6% of the median there); a slowdown of the new body by more than
/// 3% (or more than the measured spread) still fails.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_combine_norm_old_new_us() {
    use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
    use std::time::Instant;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const BN: usize = 10240;
    let bw = gpu.alloc::<u16>(BN * BN).unwrap();
    bw.copy_from_host(&vec![0u16; BN * BN]).unwrap();
    let bx = gpu.alloc::<f32>(BN).unwrap();
    bx.copy_from_host(&vec![0f32; BN]).unwrap();
    let by = gpu.alloc::<f32>(BN).unwrap();
    let blocker = |reps: usize| {
        for _ in 0..reps {
            let rc = unsafe { laiath_bf16w_matvec_f32io_m(bw.as_ptr(), bx.as_ptr(), by.as_mut_ptr(), 1, BN as i32, BN as i32) };
            assert_eq!(rc, 0, "blocker rc");
        }
    };
    blocker(20);
    gpu.sync();
    let t = Instant::now();
    blocker(20);
    gpu.sync();
    let per_ms = (t.elapsed().as_secs_f64() * 1e3 / 20.0).max(1e-3);
    let mut rng = Rng::new(0x27d1);
    let mut failures = Vec::new();
    let mut lines = 0usize;
    for &n in &[2048usize, N_EMBD] {
        let nch = n / 512;
        let d = HC * n;
        let gamma: Vec<f32> = gamma_vec(&mut rng, n);
        let w_inj = bf16_mat(&mut rng, HC * d, 0.02);
        let per_copy = d * 4 + HC * d * 2;
        let copies = 96_000_000usize.div_ceil(per_copy);
        let gs: Vec<_> = (0..copies).map(|_| { let b = gpu.alloc::<f32>(d).unwrap(); b.copy_from_host(&gamma).unwrap(); b }).collect();
        let ws: Vec<_> = (0..copies).map(|_| { let b = gpu.alloc::<u16>(HC * d).unwrap(); b.copy_from_host(&w_inj).unwrap(); b }).collect();
        for &ntok in &[1usize, 2, 3, 4, 5, 8, 9, 2048] {
            let b = KhBufs::new(&gpu, ntok, d);
            b.res.copy_from_host(&rng.f32s((ntok + 1) * d, 1.0)).unwrap();
            let dblk = gpu.alloc::<f32>(ntok * n).unwrap();
            dblk.copy_from_host(&rng.f32s(ntok * n, 1e-6)).unwrap();
            let dinp = gpu.alloc::<f32>(ntok * HC).unwrap();
            dinp.copy_from_host(&rng.f32s(ntok * HC, 1.0)).unwrap();
            let ncalls = if ntok == 2048 { 64 } else { 2 * copies };
            let mask = O_GAMMA | O_WINJ | O_XN | O_INJ;
            let sweep = |arm: KhArm| {
                for i in 0..ncalls {
                    let c = i % copies;
                    let rc = unsafe {
                        kh_call(arm, HC_MODE_COMBINE, mask, &b, dblk.as_ptr(), dinp.as_ptr(), gs[c].as_ptr(), ws[c].as_ptr(), ntok, n)
                    };
                    assert_eq!(rc, 0, "timing rc");
                }
            };
            let arms: [(&str, KhArm); 2] = [("new", KhArm::New), ("ref", KhArm::Ref)];
            // blocker covers the host submit of one sweep (>= 40 ms, >= 12 us per call)
            let reps = ((40.0f64.max(ncalls as f64 * 0.012) * 1.25 / per_ms).ceil() as usize).max(1);
            for &(_, a) in &arms {
                blocker(reps);
                sweep(a); // warm-up
            }
            gpu.sync();
            let mut us: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
            for _ in 0..5 {
                for (ai, &(_, a)) in arms.iter().enumerate() {
                    gpu.sync();
                    let t = Instant::now();
                    blocker(reps);
                    gpu.sync();
                    let tb = t.elapsed().as_secs_f64() * 1e6;
                    let t = Instant::now();
                    blocker(reps);
                    sweep(a);
                    gpu.sync();
                    let tbn = t.elapsed().as_secs_f64() * 1e6;
                    us[ai].push((tbn - tb) / ncalls as f64);
                }
            }
            let stat = |v: &Vec<f64>| {
                let mut s = v.clone();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (s[s.len() / 2], s[s.len() - 1] - s[0])
            };
            let (nu, ns) = stat(&us[0]);
            let (ru, rs) = stat(&us[1]);
            for (ai, &(name, _)) in arms.iter().enumerate() {
                let (u, s) = stat(&us[ai]);
                println!("KH1A-US nch={nch} ntok={ntok} arm={name} us={u:.3} spread_us={s:.3}");
            }
            lines += 1;
            let tol = ns.max(rs).max(0.03 * ru);
            if nu > ru + tol {
                failures.push(format!("nch={nch} ntok={ntok} new={nu:.3} ref={ru:.3} tol={tol:.3}"));
            }
        }
    }
    println!("KH1A-US-SUMMARY cases={lines} regressions={}", failures.len());
    assert_eq!(lines, 16, "a missing KH1A-US case is a FAIL");
    assert!(failures.is_empty(), "KH1A regression vs ref8501: {failures:?}");
    println!("*** PASS hc_combine_norm_old_new_us ***");
}

