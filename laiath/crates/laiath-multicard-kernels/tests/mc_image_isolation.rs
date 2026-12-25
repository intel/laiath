// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KDLL-ISO (U-ISO, plan 18.12 D-c, DA-34, RA-11, RA-10): same-process image isolation of the two SYCL images.
//!
//! One test binary links both `laiath_kernels` (single-card base entries) and `laiath_mc_kernels` (the KDLL-2a..2d
//! forks), so both SYCL device images are loaded in one process. One card, no context bound. Per family the
//! single-card entry S and the fork F are called in the order S, F, S, F, and:
//!  - self:     S1 == S2 and F1 == F2 bit for bit (a kernel resolved from the wrong image between calls shows here);
//!  - identity: the family identity holds (MoE decode / prefill: F(0,128) + F(128,128) vs S, cos >= 0.99999 and
//!              rel <= 1e-4; GDN in-proj / idx_attn: every TP2 rank output equals the matching slice of S bit for bit);
//!  - differs:  F differs from S on at least one element at the same positions (MoE: F(0,128) vs S; GDN / idx_attn:
//!              rank 1 vs the leading slice of S), so a fork that silently ran the full single-card instance fails.
//! On Linux each test also reads /proc/self/maps and asserts one mapped path for liblaiath_kernels.so and one for
//! liblaiath_mc_kernels.so, both in one directory (RA-10), printing `MC-MAPS kernels_so=<n> mc_so=<n> dirs=<k>`.
//! Every failed check panics with `ISO-FAIL family=<f> check=<self|identity|differs|maps>`.
//!
//! Inputs and seeds are the ones of the KDLL-2a..2d proofs (tests/support/kd3_tp2_shapes.rs, the MC copy), whose seeded
//! top-8 routes hit both EP halves.
//!
//! Run: cd laiath && cargo test -p laiath-multicard-kernels --features sycl --release --test mc_image_isolation -- \
//!        --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// The MC copy of the KD3 helpers (never the laiath-kernels test files). Only its pub items are used here.
#[allow(dead_code)]
#[path = "support/kd3_tp2_shapes.rs"]
mod kd3;

use kd3::{bf16, d2h, tiled, up, Arm, MoeModel, Rng, Scr, ShDev, ShHost, FFN, HIDDEN, NR, TOPK};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as q4m;
use laiath_multicard_kernels::qwen4moe_mc as mc;

fn iso_fail(family: &str, check: &str, msg: &str) -> ! {
    panic!("ISO-FAIL family={family} check={check}: {msg}");
}

/// Bitwise equality; on a mismatch fails with the count and the first differing element.
fn want_bits(family: &str, check: &str, tag: &str, got: &[f32], want: &[f32]) {
    if got.len() != want.len() {
        iso_fail(family, check, &format!("{tag}: length {} vs {}", got.len(), want.len()));
    }
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    if let Some(&i) = bad.first() {
        iso_fail(family, check, &format!("{tag}: {} of {} differ; first at {i}: {} vs {}", bad.len(), got.len(), got[i], want[i]));
    }
}

/// `differs`: at least one element of `got` differs (bitwise) from `other` at the same position.
fn want_differs(family: &str, tag: &str, got: &[f32], other: &[f32]) {
    let n = got.len().min(other.len());
    let d = (0..n).filter(|&i| got[i].to_bits() != other[i].to_bits()).count();
    println!("{family}: differs {tag}: {d} of {n} elements");
    if d == 0 {
        iso_fail(family, "differs", &format!("{tag}: all {n} elements equal"));
    }
}

/// `identity` for a rank sum: finite, cos >= 0.99999, max |d| / max |want| <= 1e-4.
fn want_close(family: &str, tag: &str, got: &[f32], want: &[f32]) {
    if got.len() != want.len() {
        iso_fail(family, "identity", &format!("{tag}: length {} vs {}", got.len(), want.len()));
    }
    let nf = got.iter().chain(want).filter(|v| !v.is_finite()).count();
    if nf != 0 {
        iso_fail(family, "identity", &format!("{tag}: {nf} non-finite values"));
    }
    let (mut dot, mut ng, mut nw, mut md, mut mw) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g as f64, w as f64);
        dot += g * w;
        ng += g * g;
        nw += w * w;
        md = md.max((g - w).abs());
        mw = mw.max(w.abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt());
    let rel = md / mw;
    println!("{family}: identity {tag}: cos {cos:.9} rel {rel:.3e}");
    if !(cos >= 0.99999 && rel <= 1e-4) {
        iso_fail(family, "identity", &format!("{tag}: cos {cos} (min 0.99999) rel {rel} (max 1e-4)"));
    }
}

fn want_rc(family: &str, tag: &str, rc: i32) {
    if rc != 0 {
        iso_fail(family, "self", &format!("{tag}: rc {rc}"));
    }
}

/// The seeded top-8 must hit both EP halves, else the EP identity proves nothing about one rank.
fn want_split(family: &str, idx: &[i32]) {
    if !(idx.iter().any(|&e| e < 128) && idx.iter().any(|&e| e >= 128)) {
        iso_fail(family, "identity", &format!("seeded top-8 {:?} does not hit both EP halves", &idx[..idx.len().min(16)]));
    }
}

/// RA-10 (Linux): one mapped path each for liblaiath_kernels.so and liblaiath_mc_kernels.so, one directory for both.
#[cfg(target_os = "linux")]
fn maps_check(family: &str) {
    use std::collections::BTreeSet;
    use std::path::Path;
    let maps = std::fs::read_to_string("/proc/self/maps")
        .unwrap_or_else(|e| iso_fail(family, "maps", &format!("read /proc/self/maps: {e}")));
    let (mut k, mut m) = (BTreeSet::new(), BTreeSet::new());
    for line in maps.lines() {
        // address perms offset dev inode [path]; the path is the 6th field (may contain spaces).
        let Some(path) = line.splitn(6, char::is_whitespace).nth(5).map(str::trim) else { continue };
        match Path::new(path).file_name().and_then(|f| f.to_str()) {
            Some("liblaiath_kernels.so") => {
                k.insert(path.to_string());
            }
            Some("liblaiath_mc_kernels.so") => {
                m.insert(path.to_string());
            }
            _ => {}
        }
    }
    let dirs: BTreeSet<String> = k
        .iter()
        .chain(&m)
        .map(|p| Path::new(p).parent().map(|d| d.display().to_string()).unwrap_or_default())
        .collect();
    println!("MC-MAPS kernels_so={} mc_so={} dirs={}", k.len(), m.len(), dirs.len());
    println!("MC-MAPS paths {:?} {:?}", k, m);
    if k.len() != 1 || m.len() != 1 || dirs.len() != 1 {
        iso_fail(family, "maps", &format!("kernels_so={} mc_so={} dirs={} ({k:?} {m:?})", k.len(), m.len(), dirs.len()));
    }
}

#[cfg(not(target_os = "linux"))]
fn maps_check(_family: &str) {}

// ------------------------------------------------------------------------------------------------------------------
// MoE fused decode, Q4_K: S = laiath_qwen4moe_moe_q4k_decode (256 experts, shared 512); F = the fork
// laiath_mc_qwen4moe_moe_q4k_decode_ep at (0, 128) and (128, 128), shared TP2 256 (seeds of moe_shared256_routed512).
// ------------------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iso_moe_q4k_decode() {
    const FAM: &str = "moe_q4k_decode";
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, Arm::Q4k, 0x4D3_40 + Arm::Q4k as u64);
    let mut rng = Rng::new(0x4D3_50 + Arm::Q4k as u64);
    let sh = ShHost::new(&mut rng);
    let (shf, sh0, sh1) = (ShDev::full(&gpu, &sh), ShDev::tp(&gpu, &sh, 0), ShDev::tp(&gpu, &sh, 1));
    let x = up(&gpu, &rng.normals(HIDDEN, 1.0));
    let s_call = |n: usize| -> (Vec<f32>, Vec<i32>) {
        let s = Scr::new(&gpu, FFN);
        want_rc(FAM, &format!("S{n}"), m.run_legacy(&shf, &x, &s));
        (s.out(), s.idx())
    };
    let f_call = |n: usize| -> [Vec<f32>; 2] {
        let mut o: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (r, (base, shd)) in [(0usize, &sh0), (128, &sh1)].into_iter().enumerate() {
            let s = Scr::new(&gpu, FFN / 2);
            want_rc(FAM, &format!("F{n} base {base}"), m.run(shd, &x, &s, base, 128, FFN / 2));
            o[r] = s.out();
        }
        o
    };
    let (s1, idx) = s_call(1);
    let f1 = f_call(1);
    let (s2, _) = s_call(2);
    let f2 = f_call(2);
    want_bits(FAM, "self", "S1 vs S2", &s2, &s1);
    want_bits(FAM, "self", "F1 vs F2 base 0", &f2[0], &f1[0]);
    want_bits(FAM, "self", "F1 vs F2 base 128", &f2[1], &f1[1]);
    want_split(FAM, &idx);
    let sum: Vec<f32> = f1[0].iter().zip(&f1[1]).map(|(a, b)| a + b).collect();
    want_close(FAM, "F(0,128) + F(128,128) vs S", &sum, &s1);
    want_differs(FAM, "F(0,128) vs S", &f1[0], &s1);
    want_differs(FAM, "F(128,128) vs S", &f1[1], &s1);
    maps_check(FAM);
    println!("*** PASS *** ISO {FAM}: S/F self-equal, EP sum == S, F != S");
}

// ------------------------------------------------------------------------------------------------------------------
// GDN fused in-proj: S = laiath_qwen4moe_gdn_inproj_decode (8192, 32, 4096, 2048); F = the fork
// laiath_mc_qwen4moe_gdn_inproj_tp2 (4096, 16, 2048, 2048) on row halves 0 and 1 (inputs of gdn_inproj_4096_16).
// ------------------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iso_gdn_inproj() {
    const FAM: &str = "gdn_inproj";
    const K: usize = 2048;
    const KB: usize = K / 32;
    let rows = [8192usize, 32, 32, 4096];
    let tp = [rows[0] / 2, rows[1] / 2, rows[2] / 2, rows[3] / 2];
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D31);
    let pool = rng.bytes(1 << 22);
    let dw: Vec<(DeviceBuffer<u16>, DeviceBuffer<u8>)> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let s: Vec<u16> = (0..r * KB).map(|_| rng.small_f16(0x1000)).collect();
            (up(&gpu, &s), up(&gpu, &tiled(&pool, r * K, i + 1)))
        })
        .collect();
    let x = up(&gpu, &rng.normals(K, 1.0));
    // n: row counts; half h: rows [h n, (h + 1) n) of every projection; fork: the TP2 fork (m = 1), else S.
    let call = |tag: &str, half: usize, n: [usize; 4], fork: bool| -> Vec<Vec<f32>> {
        let outs: Vec<DeviceBuffer<f32>> = n.iter().map(|&r| up(&gpu, &vec![f32::NAN; r])).collect();
        let p = |i: usize| unsafe {
            let o = half * n[i];
            (dw[i].0.as_ptr().add(o * KB), dw[i].1.as_ptr().add(o * K) as *const i8)
        };
        let (p0, p1, p2, p3) = (p(0), p(1), p(2), p(3));
        let (o0, o1, o2, o3) = (outs[0].as_mut_ptr(), outs[1].as_mut_ptr(), outs[2].as_mut_ptr(), outs[3].as_mut_ptr());
        let rc = unsafe {
            if fork {
                mc::laiath_mc_qwen4moe_gdn_inproj_tp2(
                    x.as_ptr(), p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1, o0, o1, o2, o3,
                    n[0] as i32, n[1] as i32, n[3] as i32, K as i32, 1)
            } else {
                q4m::laiath_qwen4moe_gdn_inproj_decode(
                    x.as_ptr(), p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1, o0, o1, o2, o3,
                    n[0] as i32, n[1] as i32, n[3] as i32, K as i32)
            }
        };
        want_rc(FAM, tag, rc);
        outs.iter().zip(n).map(|(b, r)| d2h(b, r)).collect()
    };
    let f_call = |n: usize| -> [Vec<Vec<f32>>; 2] {
        [call(&format!("F{n} half 0"), 0, tp, true), call(&format!("F{n} half 1"), 1, tp, true)]
    };
    let s1 = call("S1", 0, rows, false);
    let f1 = f_call(1);
    let s2 = call("S2", 0, rows, false);
    let f2 = f_call(2);
    for i in 0..4 {
        want_bits(FAM, "self", &format!("S1 vs S2 proj {i}"), &s2[i], &s1[i]);
        for h in 0..2 {
            want_bits(FAM, "self", &format!("F1 vs F2 proj {i} half {h}"), &f2[h][i], &f1[h][i]);
        }
    }
    for i in 0..4 {
        for h in 0..2 {
            want_bits(FAM, "identity", &format!("F half {h} proj {i} vs S rows"), &f1[h][i], &s1[i][h * tp[i]..(h + 1) * tp[i]]);
        }
    }
    let flat = |v: &[Vec<f32>]| -> Vec<f32> { v.iter().flatten().copied().collect() };
    let s_lead: Vec<f32> = (0..4).flat_map(|i| s1[i][..tp[i]].iter().copied()).collect();
    want_differs(FAM, "F half 1 vs S leading rows", &flat(&f1[1]), &s_lead);
    maps_check(FAM);
    println!("*** PASS *** ISO {FAM}: S/F self-equal, TP2 halves == S rows bit for bit, F != S");
}

// ------------------------------------------------------------------------------------------------------------------
// idx_attn decode: S = laiath_qwen4moe_idx_attn_decode 16 q / 2 kv / stride 512; F = the fork
// laiath_mc_qwen4moe_idx_attn_decode_tp2 8 q / 1 kv / stride 256 on ranks 0 and 1 (inputs of sparse_fa_8_1, pos 3001:
// sparse top-g select).
// ------------------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iso_idx_attn() {
    const FAM: &str = "idx_attn";
    const HID: usize = 2048;
    const HD: usize = 256;
    const PAGE: usize = 64;
    const MAXC: usize = 4096;
    const NB: usize = MAXC / PAGE;
    const ROWS: usize = NB * PAGE;
    const IDXR: usize = 256;
    const TOPG: i32 = 512;
    const POS: usize = 3001;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D33);
    let bfv = |v: Vec<f32>| -> Vec<u16> { v.into_iter().map(bf16).collect() };
    let iq = up(&gpu, &bfv(rng.normals(512 * HID, 0.02)));
    let ik = up(&gpu, &bfv(rng.normals(128 * HID, 0.02)));
    let qn = up(&gpu, &(0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<f32>>());
    let kn = up(&gpu, &(0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<f32>>());
    let pool0 = bfv(rng.normals(ROWS * IDXR, 1.0));
    let bt = up(&gpu, &(0..NB as i32).collect::<Vec<i32>>());
    let x = up(&gpu, &rng.normals(HID, 1.0));
    let faq = rng.normals(16 * HD, 1.0);
    let kf = bfv(rng.normals(ROWS * 512, 1.0));
    let vf = bfv(rng.normals(ROWS * 512, 1.0));
    let col = |src: &[u16], r: usize| -> Vec<u16> {
        (0..ROWS).flat_map(|row| src[row * 512 + r * HD..row * 512 + (r + 1) * HD].iter().copied()).collect()
    };
    let (kpf, vpf) = (up(&gpu, &kf), up(&gpu, &vf));
    let kps = [up(&gpu, &col(&kf, 0)), up(&gpu, &col(&kf, 1))];
    let vps = [up(&gpu, &col(&vf, 0)), up(&gpu, &col(&vf, 1))];
    let (sn, cn) = mc::idx_attn_decode_tp2_scratch(MAXC);
    let (sn_s, cn_s) = q4m::idx_attn_decode_scratch(MAXC);
    // (out [nh, 256], idx_pool after). fork false: S; true: the TP2 fork (m = 1).
    let run = |tag: &str, fork: bool, fq: &[f32], kp: &DeviceBuffer<u16>, vp: &DeviceBuffer<u16>, kvs: i32, nh: usize,
               nkv: i32| -> (Vec<f32>, Vec<u16>) {
        let pool = up(&gpu, &pool0);
        let fqd = up(&gpu, fq);
        let out = up(&gpu, &vec![f32::NAN; nh * HD]);
        let (s_n, c_n) = if fork { (sn, cn) } else { (sn_s, cn_s) };
        let scr = gpu.alloc::<f32>(s_n).unwrap();
        let ctr = up(&gpu, &vec![0u32; c_n]);
        let rc = unsafe {
            if fork {
                mc::laiath_mc_qwen4moe_idx_attn_decode_tp2(
                    x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(), bt.as_ptr(), 0,
                    NB as i32, PAGE as i32, fqd.as_ptr(), kp.as_ptr(), vp.as_ptr(), kvs, ROWS as i32, POS as i32, TOPG,
                    nh as i32, nkv, HID as i32, 64, 1.0e7, 1e-6, 1.0 / 16.0, out.as_mut_ptr(), scr.as_mut_ptr(),
                    ctr.as_mut_ptr())
            } else {
                q4m::laiath_qwen4moe_idx_attn_decode(
                    x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(), bt.as_ptr(), 0,
                    NB as i32, PAGE as i32, fqd.as_ptr(), kp.as_ptr(), vp.as_ptr(), kvs, ROWS as i32, POS as i32, TOPG,
                    nh as i32, nkv, HID as i32, 64, 1.0e7, 1e-6, 1.0 / 16.0, out.as_mut_ptr(), scr.as_mut_ptr(),
                    ctr.as_mut_ptr())
            }
        };
        want_rc(FAM, tag, rc);
        (d2h(&out, nh * HD), d2h(&pool, ROWS * IDXR))
    };
    let s_call = |n: usize| run(&format!("S{n}"), false, &faq, &kpf, &vpf, 512, 16, 2);
    let f_call = |n: usize| -> [(Vec<f32>, Vec<u16>); 2] {
        [0usize, 1].map(|r| run(&format!("F{n} rank {r}"), true, &faq[r * 8 * HD..(r + 1) * 8 * HD], &kps[r], &vps[r], 256, 8, 1))
    };
    let (s1, ps) = s_call(1);
    let f1 = f_call(1);
    let (s2, _) = s_call(2);
    let f2 = f_call(2);
    if !s1.iter().all(|v| v.is_finite()) {
        iso_fail(FAM, "self", "S1 out non-finite");
    }
    want_bits(FAM, "self", "S1 vs S2", &s2, &s1);
    for r in 0..2 {
        want_bits(FAM, "self", &format!("F1 vs F2 rank {r}"), &f2[r].0, &f1[r].0);
    }
    for r in 0..2 {
        want_bits(FAM, "identity", &format!("F rank {r} vs S heads {}..{}", 8 * r, 8 * r + 7), &f1[r].0,
                  &s1[r * 8 * HD..(r + 1) * 8 * HD]);
        if f1[r].1 != ps {
            iso_fail(FAM, "identity", &format!("F rank {r} idx_pool differs from S"));
        }
    }
    want_differs(FAM, "F rank 1 vs S heads 0..7", &f1[1].0, &s1[..8 * HD]);
    maps_check(FAM);
    println!("*** PASS *** ISO {FAM}: S/F self-equal, TP2 ranks == S heads bit for bit, F != S");
}

// ------------------------------------------------------------------------------------------------------------------
// MoE grouped prefill, IQ4_XS: S = laiath_qwen4moe_moe_iq4_prefill (256 experts); F = the fork
// laiath_mc_qwen4moe_moe_iq4_prefill_ep at (0, 128) and (128, 128), 300 rows (inputs of moe_ep_prefill(Iq4)).
// ------------------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iso_iq4_prefill() {
    const FAM: &str = "iq4_prefill";
    const ROWS: usize = 300;
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, Arm::Iq4, 0x4D3B_10 + Arm::Iq4 as u64);
    let mut rng = Rng::new(0x4D3B_20 + Arm::Iq4 as u64);
    let x = up(&gpu, &rng.normals(ROWS * HIDDEN, 1.0));
    let sb = q4m::moe_iq4_prefill_scratch_bytes(ROWS);
    // (out, global top-8 ids from the scratch). legacy: S at (0, 256); else F at (base, nl).
    let run = |tag: &str, base: usize, nl: usize, legacy: bool| -> (Vec<f32>, Vec<i32>) {
        let o = up(&gpu, &vec![f32::NAN; ROWS * HIDDEN]);
        let s = up(&gpu, &vec![0xA5u8; sb]);
        want_rc(FAM, tag, m.run_prefill(x.as_ptr(), o.as_mut_ptr(), s.as_mut_ptr(), sb, ROWS, base, nl, legacy));
        let st = d2h(&s, sb);
        let (io, _) = mc::moe_prefill_topk_offsets(ROWS);
        let ids = (0..ROWS * TOPK)
            .map(|i| i32::from_le_bytes([st[io + 4 * i], st[io + 4 * i + 1], st[io + 4 * i + 2], st[io + 4 * i + 3]]))
            .collect();
        (d2h(&o, ROWS * HIDDEN), ids)
    };
    let f_call = |n: usize| -> [Vec<f32>; 2] {
        [run(&format!("F{n} base 0"), 0, 128, false).0, run(&format!("F{n} base 128"), 128, 128, false).0]
    };
    let (s1, idx) = run("S1", 0, NR, true);
    let f1 = f_call(1);
    let (s2, _) = run("S2", 0, NR, true);
    let f2 = f_call(2);
    want_bits(FAM, "self", "S1 vs S2", &s2, &s1);
    want_bits(FAM, "self", "F1 vs F2 base 0", &f2[0], &f1[0]);
    want_bits(FAM, "self", "F1 vs F2 base 128", &f2[1], &f1[1]);
    if !idx.iter().all(|&e| (0..NR as i32).contains(&e)) {
        iso_fail(FAM, "identity", "S top-8 id outside 0..256");
    }
    want_split(FAM, &idx);
    let sum: Vec<f32> = f1[0].iter().zip(&f1[1]).map(|(a, b)| a + b).collect();
    want_close(FAM, "F(0,128) + F(128,128) vs S", &sum, &s1);
    want_differs(FAM, "F(0,128) vs S", &f1[0], &s1);
    want_differs(FAM, "F(128,128) vs S", &f1[1], &s1);
    maps_check(FAM);
    println!("*** PASS *** ISO {FAM}: S/F self-equal, EP sum == S, F != S");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
