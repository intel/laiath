// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer Q4_K lm_head decode entry `laiath_muse_glimmer_q4k_lm_head_m1_soa` (sycl/esimd_dequant_matvec.cpp):
//! m = 1, output.weight 202048 x 6656 SoA planes, q4kk K split 2 with a fixed reduction order. REORDER numerics against
//! the scalar `laiath_dequant_matvec_q4_k_soa_aosparity` kernel the shape ran before; acceptance is "no greedy flip
//! outside a near-tie" (behavioral-guidelines section 9).
//!
//! Tests:
//!   mg_lm_real_oracle_argmax   real GGUF output.weight x captured real final-norm hiddens:
//!     ORACLE  per hidden: max |logit - oracle| for the entry and the scalar kernel (oracle = CPU f32 dequant, f64
//!             accumulate), err_gap = |gap(entry) - gap(oracle)| at the oracle top-2 indices (raw logits), must be
//!             < 0.1 x the oracle top-1/top-2 gap.
//!     ARGMAX  after the model's logits head (logit_scale, then the final softcap, both read from the GGUF), the argmax
//!             over all 202048 logits of the entry equals the oracle argmax and the scalar kernel argmax on every
//!             hidden whose oracle post-head top-2 margin is above the near-tie margin 2.0; every margin is printed.
//!   mg_lm_random_vs_scalar     seeded random planes at the full shape: every logit within abs 0.05 or rel 0.05 of the
//!                              scalar kernel, all finite, rerun byte-identical.
//!   mg_lm_rejects              wrong shape, null or misaligned pointers return -1 and leave the output untouched.
//!
//! Real-data env (unset: the real test prints `MG_LM_REAL_SKIP` and returns; the runner asserts the log has no SKIP):
//!   MG_LM_GGUF        the muse-glimmer GGUF (output.weight must be Q4_K 6656 x 202048)
//!   MG_LM_HIDDEN_DIR  dir of hidden_<i>.f32 (6656 f32 each, i = 0..; at least 4), the prefill last-row final-norm
//!                     hidden written by LAIATH_DUMP_FINAL_HIDDEN (diagnostics build)
//!
//! Run: cargo test --release --offline -p laiath-kernels --features sycl --test gpu_muse_q4k_lm_head_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const NR: usize = 202048;
const NC: usize = 6656;
const BPR: usize = NC / 256;
const NBLK: usize = NR * BPR;
const NEAR_TIE: f64 = 2.0;

struct Planes { d: Vec<u16>, dm: Vec<u16>, sc: Vec<u8>, qs: Vec<u8> }

struct DevPlanes { d: DeviceBuffer<u16>, dm: DeviceBuffer<u16>, sc: DeviceBuffer<u8>, qs: DeviceBuffer<u8> }

fn upload(gpu: &GpuDevice, p: &Planes) -> DevPlanes {
    let d = gpu.alloc::<u16>(NBLK).unwrap();
    d.copy_from_host(&p.d).unwrap();
    let dm = gpu.alloc::<u16>(NBLK).unwrap();
    dm.copy_from_host(&p.dm).unwrap();
    let sc = gpu.alloc::<u8>(NBLK * 12).unwrap();
    sc.copy_from_host(&p.sc).unwrap();
    let qs = gpu.alloc::<u8>(NBLK * 128).unwrap();
    qs.copy_from_host(&p.qs).unwrap();
    DevPlanes { d, dm, sc, qs }
}

/// 0 = the new entry, 1 = the scalar aosparity kernel (the shape's previous path). Returns the 202048 raw logits.
fn run(gpu: &GpuDevice, w: &DevPlanes, x: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>, which: u8) -> Vec<f32> {
    let rc = unsafe {
        let (d, dm, sc, qs) = (w.d.as_ptr() as *const u8, w.dm.as_ptr() as *const u8, w.sc.as_ptr(), w.qs.as_ptr());
        if which == 0 {
            dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa(d, dm, sc, qs, x.as_ptr(), y.as_mut_ptr(), NR as i32, NC as i32)
        } else {
            dequant::laiath_dequant_matvec_q4_k_soa_aosparity(d, dm, sc, qs, x.as_ptr(), y.as_mut_ptr(), NR as i32, NC as i32)
        }
    };
    assert_eq!(rc, 0, "lm_head which={which} rc={rc}");
    gpu.sync();
    let mut out = vec![0f32; NR];
    y.copy_to_host(&mut out).unwrap();
    out
}

/// CPU oracle: f32 dequant with the kernels' factorisation (d * sc * q - dmin * mn), f64 accumulate, row-parallel.
fn oracle(p: &Planes, x: &[f32]) -> Vec<f64> {
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk = NR.div_ceil(nt);
    let mut out = vec![0f64; NR];
    std::thread::scope(|s| {
        for (ci, o) in out.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                for (ri, slot) in o.iter_mut().enumerate() {
                    let row = ci * chunk + ri;
                    let mut sum = 0f64;
                    for b in 0..BPR {
                        let bi = row * BPR + b;
                        let d = half::f16::from_bits(p.d[bi]).to_f32();
                        let dm = half::f16::from_bits(p.dm[bi]).to_f32();
                        let q = &p.sc[bi * 12..bi * 12 + 12];
                        let (mut scv, mut mnv) = ([0f32; 8], [0f32; 8]);
                        for j in 0..4 {
                            scv[j] = (q[j] & 63) as f32;
                            mnv[j] = (q[j + 4] & 63) as f32;
                        }
                        for j in 4..8 {
                            scv[j] = ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32;
                            mnv[j] = ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32;
                        }
                        let qq = &p.qs[bi * 128..bi * 128 + 128];
                        for c in 0..4 {
                            for l in 0..32 {
                                let by = qq[c * 32 + l];
                                let wlo = d * scv[2 * c] * (by & 0xF) as f32 - dm * mnv[2 * c];
                                let whi = d * scv[2 * c + 1] * (by >> 4) as f32 - dm * mnv[2 * c + 1];
                                sum += wlo as f64 * x[b * 256 + 2 * c * 32 + l] as f64;
                                sum += whi as f64 * x[b * 256 + (2 * c + 1) * 32 + l] as f64;
                            }
                        }
                    }
                    *slot = sum;
                }
            });
        }
    });
    out
}

/// (top1, top2) indices, first index wins ties (like the product argmax).
fn top2<T: PartialOrd + Copy>(v: &[T]) -> (usize, usize) {
    let (mut a, mut b) = (0usize, usize::MAX);
    for i in 1..v.len() {
        if v[i] > v[a] { b = a; a = i; } else if b == usize::MAX || v[i] > v[b] { b = i; }
    }
    (a, b)
}

/// The muse-glimmer logits head (decode.rs `muse_glimmer_logits_head`): x * logit_scale, then softcap * tanh(x / softcap).
fn head(x: f64, scale: f64, softcap: f64) -> f64 {
    let s = x * scale;
    if softcap > 0.0 { softcap * (s / softcap).tanh() } else { s }
}

fn real_env() -> Option<(String, std::path::PathBuf)> {
    let g = std::env::var("MG_LM_GGUF").ok().filter(|s| !s.is_empty());
    let h = std::env::var("MG_LM_HIDDEN_DIR").ok().filter(|s| !s.is_empty());
    assert_eq!(g.is_some(), h.is_some(), "MG_LM_GGUF and MG_LM_HIDDEN_DIR must be set together: partial env is an error, not a skip");
    Some((g?, std::path::PathBuf::from(h?)))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_lm_real_oracle_argmax() {
    use std::io::{Read, Seek, SeekFrom};
    let Some((path, hdir)) = real_env() else {
        println!("MG_LM_REAL_SKIP MG_LM_GGUF / MG_LM_HIDDEN_DIR unset; this is not a pass");
        return;
    };
    let gg = laiath_model::gguf::GgufFile::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let t = gg.tensor_info("output.weight").expect("no output.weight").clone();
    assert_eq!(t.dtype, 12, "output.weight is {} not Q4_K", t.dtype_name());
    assert_eq!(t.dims, vec![NC as u64, NR as u64], "output.weight dims {:?}", t.dims);
    let scale = gg.metadata.get("muse-glimmer.logit_scale").and_then(|v| v.as_f32()).expect("muse-glimmer.logit_scale") as f64;
    let softcap = gg.metadata.get("muse-glimmer.final_logit_softcapping").and_then(|v| v.as_f32()).unwrap_or(0.0) as f64;
    let mut raw = vec![0u8; NBLK * 144];
    let mut f = std::fs::File::open(&path).unwrap();
    f.seek(SeekFrom::Start(gg.tensor_data_offset(&t))).unwrap();
    f.read_exact(&mut raw).unwrap();
    let mut p = Planes { d: Vec::with_capacity(NBLK), dm: Vec::with_capacity(NBLK), sc: Vec::with_capacity(NBLK * 12), qs: Vec::with_capacity(NBLK * 128) };
    for b in raw.chunks_exact(144) {
        p.d.push(u16::from_le_bytes([b[0], b[1]]));
        p.dm.push(u16::from_le_bytes([b[2], b[3]]));
        p.sc.extend_from_slice(&b[4..16]);
        p.qs.extend_from_slice(&b[16..144]);
    }
    drop(raw);
    let mut hid: Vec<(usize, Vec<f32>)> = Vec::new();
    for i in 0..64usize {
        let Ok(b) = std::fs::read(hdir.join(format!("hidden_{i}.f32"))) else { continue };
        assert_eq!(b.len(), NC * 4, "hidden_{i}.f32 is not {NC} f32");
        let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(v.iter().all(|x| x.is_finite()), "hidden_{i}.f32 has NaN/Inf");
        hid.push((i, v));
    }
    assert!(hid.len() >= 4, "need >= 4 captured hiddens in {}, found {}", hdir.display(), hid.len());
    println!("REAL_LM output.weight Q4_K {NR}x{NC} logit_scale={scale} softcap={softcap} hiddens={}", hid.len());

    let gpu = GpuDevice::init().expect("GPU init");
    let w = upload(&gpu, &p);
    let x = gpu.alloc::<f32>(NC).unwrap();
    let y = gpu.alloc::<f32>(NR).unwrap();
    let (mut checked, mut engaged, mut fails) = (0usize, false, Vec::new());
    for (i, h) in &hid {
        x.copy_from_host(h).unwrap();
        let new = run(&gpu, &w, &x, &y, 0);
        let fb = run(&gpu, &w, &x, &y, 1);
        assert!(new.iter().chain(fb.iter()).all(|v| v.is_finite()), "hidden_{i}: non-finite logit");
        engaged |= new.iter().zip(&fb).any(|(a, b)| a.to_bits() != b.to_bits());
        let orc = oracle(&p, h);
        let maxabs = |a: &[f32]| a.iter().zip(&orc).map(|(v, r)| (*v as f64 - r).abs()).fold(0.0, f64::max);
        let (o1, o2) = top2(&orc);
        let gap_o = orc[o1] - orc[o2];
        let err_gap = ((new[o1] as f64 - new[o2] as f64) - gap_o).abs();
        let err_gap_fb = ((fb[o1] as f64 - fb[o2] as f64) - gap_o).abs();
        let hn: Vec<f64> = new.iter().map(|v| head(*v as f64, scale, softcap)).collect();
        let hf: Vec<f64> = fb.iter().map(|v| head(*v as f64, scale, softcap)).collect();
        let ho: Vec<f64> = orc.iter().map(|v| head(*v, scale, softcap)).collect();
        let (a_new, a_fb, (a_or, a_or2)) = (top2(&hn).0, top2(&hf).0, top2(&ho));
        let margin = ho[a_or] - ho[a_or2];
        println!("ORACLE hidden_{i} max_abs_new={:.4e} max_abs_scalar={:.4e} raw_gap={gap_o:.4} err_gap={err_gap:.4e} err_gap_scalar={err_gap_fb:.4e}",
                 maxabs(&new), maxabs(&fb));
        println!("ARGMAX hidden_{i} new={a_new} scalar={a_fb} oracle={a_or} post_head_margin={margin:.4} near_tie={}", margin <= NEAR_TIE);
        if !(err_gap < 0.1 * gap_o) { fails.push(format!("hidden_{i}: err_gap {err_gap:e} >= 0.1 x gap {gap_o:e}")); }
        if margin > NEAR_TIE {
            checked += 1;
            if a_new != a_or || a_fb != a_or { fails.push(format!("hidden_{i}: argmax new {a_new} scalar {a_fb} oracle {a_or} margin {margin}")); }
        }
    }
    println!("MG_LM_REAL hiddens={} argmax_checked={checked} engaged={engaged}", hid.len());
    assert!(engaged, "entry output equals the scalar kernel bits on every hidden: the entry did not run (stale build?)");
    assert!(checked >= 4, "fewer than 4 hiddens above the near-tie margin");
    assert!(fails.is_empty(), "{fails:?}");
    println!("*** PASS *** mg_lm_real_oracle_argmax");
}

/// Seeded random Q4_K planes at the full shape (d / dmin about the real output.weight range).
fn random_planes(seed: u64) -> (Planes, Vec<f32>) {
    let mut st = seed;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut p = Planes { d: Vec::with_capacity(NBLK), dm: Vec::with_capacity(NBLK), sc: vec![0u8; NBLK * 12], qs: vec![0u8; NBLK * 128] };
    for _ in 0..NBLK {
        let r = next();
        p.d.push(half::f16::from_f32(2e-3 * (0.25 + ((r >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits());
        p.dm.push(half::f16::from_f32(1e-3 * (0.25 + ((r >> 20) & 0xFFFF) as f32 / 65536.0)).to_bits());
    }
    for c in p.sc.chunks_exact_mut(8).chain(p.qs.chunks_exact_mut(8)) { c.copy_from_slice(&next().to_le_bytes()); }
    let x: Vec<f32> = (0..NC).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    (p, x)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_lm_random_vs_scalar() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (p, xh) = random_planes(0x4d47_4c4d_5134_4b01);
    let w = upload(&gpu, &p);
    let x = gpu.alloc::<f32>(NC).unwrap();
    x.copy_from_host(&xh).unwrap();
    let y = gpu.alloc::<f32>(NR).unwrap();
    let fb = run(&gpu, &w, &x, &y, 1);
    let new = run(&gpu, &w, &x, &y, 0);
    let again = run(&gpu, &w, &x, &y, 0);
    assert!(new.iter().all(|v| v.is_finite()), "non-finite logit");
    let (mut bad, mut max_abs, mut max_rel) = (0usize, 0f64, 0f64);
    for (a, b) in new.iter().zip(&fb) {
        let (a, b) = (*a as f64, *b as f64);
        let e = (a - b).abs();
        let r = e / b.abs().max(1e-30);
        max_abs = max_abs.max(e);
        if b.abs() > 1.0 { max_rel = max_rel.max(r); }
        if !(e <= 0.05 || r <= 0.05) { bad += 1; }
    }
    let bitdiff = new.iter().zip(&fb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let rerun_eq = new.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("MG_LM_RANDOM max_abs={max_abs:.4e} max_rel(|ref|>1)={max_rel:.4e} out_of_tol={bad} bitdiff_vs_scalar={bitdiff}/{NR} rerun_equal={rerun_eq}");
    assert_eq!(bad, 0, "{bad} logits outside abs 0.05 / rel 0.05 of the scalar kernel");
    assert!(rerun_eq, "rerun not byte-identical");
    println!("*** PASS *** mg_lm_random_vs_scalar");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_lm_rejects() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Planes are never read on a declined call; the buffers are full size so an accidental launch stays in bounds.
    let d = gpu.alloc::<u16>(NBLK + 8).unwrap();
    let dm = gpu.alloc::<u16>(NBLK + 8).unwrap();
    let sc = gpu.alloc::<u8>(NBLK * 12 + 64).unwrap();
    let qs = gpu.alloc::<u8>(NBLK * 128 + 64).unwrap();
    let x = gpu.alloc::<f32>(NC + 16).unwrap();
    let y = gpu.alloc::<f32>(NR + 16).unwrap();
    const SENT: u32 = 0x7fc0_beef;
    let sentinel = vec![f32::from_bits(SENT); NR + 16];
    let (pd, pm, ps, pq) = (d.as_ptr() as *const u8, dm.as_ptr() as *const u8, sc.as_ptr(), qs.as_ptr());
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    type Args = (&'static str, *const u8, *const u8, *const u8, *const u8, *const f32, *mut f32, i32, i32);
    let n = NR as i32;
    let k = NC as i32;
    let cases: Vec<Args> = unsafe { vec![
        ("nrows_202047", pd, pm, ps, pq, px, py, n - 1, k),
        ("nrows_202049", pd, pm, ps, pq, px, py, n + 1, k),
        ("nrows_0", pd, pm, ps, pq, px, py, 0, k),
        ("ncols_6400", pd, pm, ps, pq, px, py, n, 6400),
        ("ncols_6912", pd, pm, ps, pq, px, py, n, 6912),
        ("null_d", std::ptr::null(), pm, ps, pq, px, py, n, k),
        ("null_qs", pd, pm, ps, std::ptr::null(), px, py, n, k),
        ("null_input", pd, pm, ps, pq, std::ptr::null(), py, n, k),
        ("null_output", pd, pm, ps, pq, px, std::ptr::null_mut(), n, k),
        ("qs_plus8", pd, pm, ps, pq.add(8), px, py, n, k),
        ("input_plus4b", pd, pm, ps, pq, px.add(1), py, n, k),
        ("scales_plus2", pd, pm, ps.add(2), pq, px, py, n, k),
        ("output_plus2b", pd, pm, ps, pq, px, (py as *mut u8).add(2) as *mut f32, n, k),
        ("d_plus1", pd.add(1), pm, ps, pq, px, py, n, k),
        ("dmin_plus1", pd, pm.add(1), ps, pq, px, py, n, k),
    ] };
    for (name, a, b, c, e, xi, yo, nr, nc) in cases {
        y.copy_from_host(&sentinel).unwrap();
        gpu.sync();
        let rc = unsafe { dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa(a, b, c, e, xi, yo, nr, nc) };
        gpu.sync();
        let mut h = vec![0f32; NR + 16];
        y.copy_to_host(&mut h).unwrap();
        let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
        println!("MG_LM_REJECT {name}: rc {rc} touched {touched}");
        assert_eq!(rc, -1, "{name}: rc {rc}, want -1");
        assert_eq!(touched, 0, "{name}: {touched} output words written");
    }
    println!("*** PASS *** mg_lm_rejects");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
