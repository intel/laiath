// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV (sycl/esimd_muse_glimmer_draft_q4k_m16_lgrf.cpp, LGRF lib):
//! `laiath_muse_glimmer_draft_q4k_m16_lgrf` and its input pack `laiath_muse_glimmer_draft_q4k_m16_pack_lgrf`, against
//! the shared entry it replaces on the muse-glimmer drafter (`laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf`) and an f64
//! reference. One test per drafter shape class (nrows x ncols): 19968 x 6656 (ffn gate / up), 6656 x 19968 (ffn down),
//! 1024 x 6656 (attn k / v), 4096 x 6656 (attn q), 6656 x 4096 (attn output); each has its own work split.
//!
//! Each test, on seeded synthetic Q4_K SOA planes (d 5e-4..2.5e-3, dmin 2.5e-4..1.25e-3, random scale bytes and
//! nibbles) and 16 bf16 input rows (about N(0, 1); row 3 carries 8 channels of magnitude 40..75), m = 16:
//!   PATH     the packed-input launch (pack, then the entry with the packed copy) and the gather launch (packed null)
//!            are bit-equal: the two read paths of the same work split give the same bits.
//!   R2R      the packed launch twice more, with the shared entry launched in between: byte-identical.
//!   REF      every element against an f64 dot of the exact dequantized weights and the exact bf16 inputs:
//!            |y - exact| / sum|t| <= 2e-3 (two fp16 roundings of 2^-11 each per term plus f32 sums) and cosine
//!            >= 0.9999 per input row; the shared entry is checked the same way and both are printed.
//!   SHARED   |y - y_shared| / sum|t| <= 1e-5 per element (only the order of the f32 K sums differs).
//!   ROT      input rows rotated by 5: output row r is bit-equal to row (r + 5) % 16 of the unrotated launch.
//!   M        m = 7 (pack and entry): rows 0..7 bit-equal to the m = 16 rows, the words past 7 * nrows keep their
//!            sentinel; at m = 16 the words past 16 * nrows keep theirs.
//!   ALIGN    output offset by one float (not 16-byte aligned): rc 0 and bit-equal to the shared entry on the same
//!            output offset (the LGRF entry runs the shared entry).
//! The tests panic when no GPU is found (`GpuDevice::init().expect`), never self-skip.
//!
//! Run: cd laiath && cargo test --release -p laiath-kernels --features sycl --test gpu_muse_glimmer_draft_q4k_test --
//!      --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf as shared_entry, laiath_muse_glimmer_draft_q4k_m16_lgrf as mg_entry,
    laiath_muse_glimmer_draft_q4k_m16_pack_lgrf as mg_pack,
};
use laiath_kernels::gpu::GpuDevice;

const M: usize = 16;
const PAD: usize = 64;
const SENT: u32 = 0x7fc0_beef;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Planes { d: Vec<u16>, dm: Vec<u16>, sc: Vec<u8>, qs: Vec<u8> }

fn xorshift(seed: u64) -> impl FnMut() -> u64 {
    let mut st = seed;
    move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st }
}

fn synth_planes(nr: usize, nc: usize, seed: u64) -> Planes {
    let mut next = xorshift(seed);
    let nblk = nr * (nc / 256);
    let d = (0..nblk).map(|_| half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let dm = (0..nblk).map(|_| half::f16::from_f32(1e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let mut sc = vec![0u8; nblk * 12];
    let mut qs = vec![0u8; nblk * 128];
    for c in sc.chunks_exact_mut(4).chain(qs.chunks_exact_mut(4)) { c.copy_from_slice(&(next() as u32).to_le_bytes()); }
    Planes { d, dm, sc, qs }
}

/// bf16 bits of 16 input rows, about N(0, 1); row 3 has 8 outlier channels of magnitude 40..75.
fn synth_input(nc: usize, seed: u64) -> Vec<u16> {
    let mut next = xorshift(seed);
    let mut x: Vec<f32> = (0..M * nc)
        .map(|_| {
            let u: f64 = (0..4).map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64).sum();
            ((u - 2.0) * 1.732) as f32
        })
        .collect();
    for j in 0..8usize {
        let c = (next() as usize) % nc;
        let mag = 40.0 + (j as f32) * 5.0;
        x[3 * nc + c] = if j % 2 == 0 { mag } else { -mag };
    }
    x.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect()
}

/// f64 reference: (exact, sum |t|) per output element [M, nr], exact Q4_K weights times exact bf16 inputs.
fn reference(p: &Planes, nr: usize, nc: usize, x: &[u16]) -> Vec<(f64, f64)> {
    let bpr = nc / 256;
    let xf: Vec<f64> = x.iter().map(|b| half::bf16::from_bits(*b).to_f32() as f64).collect();
    let mut out = vec![(0f64, 0f64); M * nr];
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk = nr.div_ceil(nt);
    let mut per_row = vec![[(0f64, 0f64); M]; nr];
    std::thread::scope(|s| {
        for (ci, o) in per_row.chunks_mut(chunk).enumerate() {
            let xf = &xf;
            s.spawn(move || {
                let mut w = vec![0f64; nc];
                for (ri, slot) in o.iter_mut().enumerate() {
                    let row = ci * chunk + ri;
                    for b in 0..bpr {
                        let bi = row * bpr + b;
                        let dv = half::f16::from_bits(p.d[bi]).to_f32() as f64;
                        let mv = half::f16::from_bits(p.dm[bi]).to_f32() as f64;
                        let q = &p.sc[bi * 12..bi * 12 + 12];
                        for j in 0..8usize {
                            let (s6, m6) = if j < 4 {
                                (q[j] & 63, q[j + 4] & 63)
                            } else {
                                ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                            };
                            for l in 0..32usize {
                                let by = p.qs[bi * 128 + (j / 2) * 32 + l];
                                let nib = if j % 2 == 0 { by & 0xF } else { by >> 4 };
                                w[b * 256 + j * 32 + l] = dv * s6 as f64 * nib as f64 - mv * m6 as f64;
                            }
                        }
                    }
                    for (r, e) in slot.iter_mut().enumerate() {
                        let xr = &xf[r * nc..(r + 1) * nc];
                        let (mut exact, mut mag) = (0f64, 0f64);
                        for k in 0..nc { let t = w[k] * xr[k]; exact += t; mag += t.abs(); }
                        *e = (exact, mag);
                    }
                }
            });
        }
    });
    for (n, rows) in per_row.iter().enumerate() {
        for r in 0..M { out[r * nr + n] = rows[r]; }
    }
    out
}

fn nbits(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count() }

/// (max |y - exact| / sum|t|, min cosine over rows) of `y` [M, nr] against the reference.
fn ref_err(y: &[f32], r: &[(f64, f64)], nr: usize) -> (f64, f64) {
    let mut emax = 0f64;
    let mut cmin = 1f64;
    for row in 0..M {
        let (mut dot, mut ny, mut ne) = (0f64, 0f64, 0f64);
        for n in 0..nr {
            let (exact, mag) = r[row * nr + n];
            let v = y[row * nr + n] as f64;
            assert!(v.is_finite(), "row {row} col {n} not finite");
            emax = emax.max((v - exact).abs() / mag.max(1e-30));
            dot += v * exact; ny += v * v; ne += exact * exact;
        }
        cmin = cmin.min(dot / (ny.sqrt() * ne.sqrt()).max(1e-300));
    }
    (emax, cmin)
}

fn check(tag: &str, nr: usize, nc: usize, seed: u64) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let p = synth_planes(nr, nc, seed);
    let x = synth_input(nc, seed ^ 0x5eed);
    let mut xrot = vec![0u16; x.len()];
    for r in 0..M { xrot[r * nc..(r + 1) * nc].copy_from_slice(&x[((r + 5) % M) * nc..((r + 5) % M + 1) * nc]); }
    let dd = gpu.alloc::<u16>(p.d.len()).expect("alloc d"); dd.copy_from_host(&p.d).expect("h2d d");
    let ddm = gpu.alloc::<u16>(p.dm.len()).expect("alloc dmin"); ddm.copy_from_host(&p.dm).expect("h2d dmin");
    let dsc = gpu.alloc::<u8>(p.sc.len()).expect("alloc sc"); dsc.copy_from_host(&p.sc).expect("h2d sc");
    let dqs = gpu.alloc::<u8>(p.qs.len()).expect("alloc qs"); dqs.copy_from_host(&p.qs).expect("h2d qs");
    let dx = gpu.alloc::<u16>(x.len()).expect("alloc x"); dx.copy_from_host(&x).expect("h2d x");
    let dxr = gpu.alloc::<u16>(x.len()).expect("alloc xrot"); dxr.copy_from_host(&xrot).expect("h2d xrot");
    let dpk = gpu.alloc::<u16>(M * nc).expect("alloc packed");
    let tot = M * nr + PAD;
    let dy = gpu.alloc::<f32>(tot).expect("alloc y");
    assert_eq!(dy.as_ptr() as usize % 16, 0, "{tag}: output buffer not 16-byte aligned");
    assert_eq!(dpk.as_ptr() as usize % 16, 0, "{tag}: packed buffer not 16-byte aligned");
    let (pd, pm, ps, pq) = (dd.as_ptr() as *const u8, ddm.as_ptr() as *const u8, dsc.as_ptr(), dqs.as_ptr());
    let sent = vec![f32::from_bits(SENT); tot];
    // One launch on output offset `off` floats; returns the m * nr view and checks the sentinel outside it.
    let run = |which: &str, xin: *const u16, packed: bool, m: usize, off: usize| -> Vec<f32> {
        dy.copy_from_host(&sent).expect("h2d sentinel");
        let y = unsafe { dy.as_mut_ptr().add(off) };
        let rc = unsafe {
            match which {
                "shared" => shared_entry(pd, pm, ps, pq, xin, y, nr as i32, nc as i32, m as i32),
                _ => {
                    let pk = if packed {
                        let rc = mg_pack(xin, dpk.as_mut_ptr(), nc as i32, m as i32);
                        assert_eq!(rc, 0, "{tag}: pack m={m} rc {rc}");
                        dpk.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    mg_entry(pd, pm, ps, pq, xin, pk, y, nr as i32, nc as i32, m as i32)
                }
            }
        };
        assert_eq!(rc, 0, "{tag}: {which} packed={packed} m={m} off={off} rc {rc}");
        gpu.sync();
        let mut h = vec![0f32; tot];
        dy.copy_to_host(&mut h).expect("d2h y");
        let outside = h.iter().enumerate().filter(|(i, v)| (*i < off || *i >= off + m * nr) && v.to_bits() != SENT).count();
        assert_eq!(outside, 0, "{tag}: {which} packed={packed} m={m} off={off}: {outside} words outside the view written");
        h[off..off + m * nr].to_vec()
    };

    let pkd = run("mg", dx.as_ptr(), true, M, 0);
    let gat = run("mg", dx.as_ptr(), false, M, 0);
    assert_eq!(nbits(&pkd, &gat), 0, "{tag} PATH: packed and gather launches differ");
    let sh = run("shared", dx.as_ptr(), false, M, 0);
    let r2 = run("mg", dx.as_ptr(), true, M, 0);
    let _ = run("shared", dx.as_ptr(), false, M, 0);
    let r3 = run("mg", dx.as_ptr(), true, M, 0);
    assert_eq!(nbits(&pkd, &r2) + nbits(&pkd, &r3), 0, "{tag} R2R: reruns differ");
    println!("MGDQ4 {tag} PATH packed == gather, R2R x3 byte-identical");

    let rf = reference(&p, nr, nc, &x);
    let (e_mg, c_mg) = ref_err(&pkd, &rf, nr);
    let (e_sh, c_sh) = ref_err(&sh, &rf, nr);
    println!("MGDQ4 {tag} REF new max|y-exact|/sum|t| {e_mg:.3e} min cos {c_mg:.9} | shared {e_sh:.3e} {c_sh:.9}");
    assert!(e_mg <= 2e-3 && c_mg >= 0.9999, "{tag} REF: new {e_mg:e} cos {c_mg}");
    assert!(e_sh <= 2e-3 && c_sh >= 0.9999, "{tag} REF: shared {e_sh:e} cos {c_sh}");
    let mut e_ns = 0f64;
    let mut differ = 0usize;
    for i in 0..M * nr {
        e_ns = e_ns.max((pkd[i] as f64 - sh[i] as f64).abs() / rf[i].1.max(1e-30));
        differ += (pkd[i].to_bits() != sh[i].to_bits()) as usize;
    }
    println!("MGDQ4 {tag} SHARED max|y-y_shared|/sum|t| {e_ns:.3e} ({differ} of {} words differ)", M * nr);
    assert!(e_ns <= 1e-5, "{tag} SHARED: {e_ns:e}");

    let rot = run("mg", dxr.as_ptr(), true, M, 0);
    let mut rd = 0usize;
    for r in 0..M { rd += nbits(&rot[r * nr..(r + 1) * nr], &pkd[((r + 5) % M) * nr..((r + 5) % M + 1) * nr]); }
    assert_eq!(rd, 0, "{tag} ROT: {rd} words differ after rotating the input rows by 5");
    let m7 = run("mg", dx.as_ptr(), true, 7, 0);
    assert_eq!(nbits(&m7, &pkd[..7 * nr]), 0, "{tag} M: m = 7 rows differ from the m = 16 rows");
    println!("MGDQ4 {tag} ROT(5) bit-equal, M(7) rows bit-equal, sentinels kept");

    let ua = run("mg", dx.as_ptr(), true, M, 1);
    let us = run("shared", dx.as_ptr(), false, M, 1);
    assert_eq!(nbits(&ua, &us), 0, "{tag} ALIGN: unaligned output differs from the shared entry");
    println!("MGDQ4 {tag} ALIGN unaligned output == shared entry");
    println!("*** PASS *** {tag}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_draft_q4k_m16_ffn_gate_up_19968x6656() { check("ffn_gate_up 19968x6656", 19968, 6656, 0x4d47_4451_0001); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_draft_q4k_m16_ffn_down_6656x19968() { check("ffn_down 6656x19968", 6656, 19968, 0x4d47_4451_0002); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_draft_q4k_m16_attn_kv_1024x6656() { check("attn_kv 1024x6656", 1024, 6656, 0x4d47_4451_0003); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_draft_q4k_m16_attn_q_4096x6656() { check("attn_q 4096x6656", 4096, 6656, 0x4d47_4451_0004); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mg_draft_q4k_m16_attn_out_6656x4096() { check("attn_out 6656x4096", 6656, 4096, 0x4d47_4451_0005); }
