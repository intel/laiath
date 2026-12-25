// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! QD2 MoE down + RT2 router (task 12-11-qwen38-flash-iq2-mtp, perf round; hotspots
//! `Q2_0ScatteredRowTileKernel` and `matvec_f32_batched`).
//!   - QD2 serves `laiath_esimd_dequant_matvec_q2_0_scattered_m` at ncols = 640 (esimd_q2_0.cpp):
//!     whole-region aligned block loads, R = 8 or 4 rows per thread, cross-slot dedup of a weight
//!     pointer shared by several slots (verify rows). Default OFF: `LAIATH_QD2=1` (read per call)
//!     opts in, unset or `0` = KD-12 (these tests set `LAIATH_QD2=1` as their baseline).
//!   - RT2 = `laiath_matvec_f32_batched_rt2` (ESIMD form of `laiath_matvec_f32_batched`, weights read
//!     once for up to 8 tokens) and `laiath_top_k_softmax_rows` (one launch for m rows of the
//!     KD-11 rank top-k), element_wise.cpp. `LAIATH_RT2=0` = the decode kernels.
//!
//! Contract proved here (MTP == AR byte equality depends on it):
//!   - QD2 == KD-12 bit-exact: decode slots (n_batch = 10, m = 1), verify rows (n_batch = 1,
//!     m = m_rows * 10) for m_rows = 1..=5 and 8 with no / partial / full cross-row sharing, R in
//!     {8, 4}; every rows-call row == the decode call over that row (the AR path); null slots +0;
//!     2-byte misaligned slot pointers (gather path); slots past n_slots untouched; R2R 8 runs;
//!     per slot vs the CPU oracle (`dequant_row(42)`, f64 dots) cosine >= 0.9999;
//!   - RT2 router == `laiath_matvec_f32_batched` bit-exact for M = 1..=8, nrows 513 and 512, rows
//!     per thread 1 / 2 / 4, and the fallback shape (ncols % 128 != 0); CPU oracle cosine >= 0.9999;
//!   - top-k rows == per-row `laiath_top_k_softmax` (indices and weights bit-exact) for m = 1..=5,
//!     stride 513 / 512, incl. tied logits and a NaN.
//! `qd2_rt2_bench` measures per-call device time (main-queue stamp kernels) old vs new at the
//! qwen4exp shapes for AR (M = 1) and verify (m = 2, 3 with a stated distinct-expert count).
//!
//! Needs a GPU. The toggles are an in-process `set_var` read by the kernel DLL's getenv: LINUX
//! ONLY (on Windows the toggling tests print `BLOCKED platform=windows` and prove nothing). Every
//! test that sets a variable holds `EnvGuard` (process mutex + reset on drop).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_q38_qd2_down_router_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m as scattered;
use laiath_kernels::elementwise::{laiath_matvec_f32_batched_rt2 as rt2, laiath_top_k_softmax, laiath_top_k_softmax_rows};
use laiath_kernels::elementwise_q4_0::laiath_matvec_f32_batched as batched_old;
use laiath_kernels::gpu::{prefetch_test, DeviceBuffer, GpuDevice};
use laiath_model::dequant_ref::dequant_row;

const HID: usize = 2560; // down nrows / router ncols
const N_FF: usize = 640; // down ncols
const TOPK: usize = 10;
const ROW_B: usize = N_FF / 64 * 18; // 180 B per down row
const EXP_B: usize = HID * ROW_B; // 460800 B per down matrix
const N_EXP: usize = 512;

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
    fn f32s(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.unit()).collect() }
}

/// Random Q2_0 blocks (18 B: fp16 d finite normal, 16 code bytes, all four codes).
fn gen_q2(rng: &mut Rng, nbytes: usize) -> Vec<u8> {
    let mut w = vec![0u8; nbytes];
    for blk in w.chunks_mut(18) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        let e = 8 + (rng.next() % 5) as u16;
        let d = (((rng.next() & 1) as u16) << 15) | (e << 10) | (rng.next() & 0x3FF) as u16;
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    w
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

/// Bit-exact compare; on mismatch reports the count, first index and max |diff|.
fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let bad: Vec<usize> = (0..a.len()).filter(|&i| a[i].to_bits() != b[i].to_bits()).collect();
    if !bad.is_empty() {
        let md = bad.iter().map(|&i| (a[i] - b[i]).abs()).fold(0f32, f32::max);
        let i = bad[0];
        panic!("{what}: {} of {} floats differ, first [{i}] {:e} vs {:e}, max |diff| {md:e}", bad.len(), a.len(), a[i], b[i]);
    }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() { d.copy_from_host(v).unwrap(); }
    d
}

#[allow(unused_unsafe)]
fn set_env(k: &str, v: Option<&str>) {
    // SAFETY: tests holding EnvGuard are serialised; the kernel entries read these per call.
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

fn reset_env() {
    for k in ["LAIATH_QD2", "LAIATH_QD2_R", "LAIATH_RT2", "LAIATH_RT2_RT", "LAIATH_KD12"] { set_env(k, None); }
}

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
struct EnvGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl EnvGuard {
    fn take() -> Self {
        let g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_env();
        // QD2 defaults OFF in the kernel (KD-12); these tests compare QD2 against KD-12, so the
        // baseline env opts QD2 in and `with_env(LAIATH_QD2=0)` selects KD-12.
        set_env("LAIATH_QD2", Some("1"));
        EnvGuard(g)
    }
}
impl Drop for EnvGuard {
    fn drop(&mut self) { reset_env(); }
}

fn with_env<T>(env: &[(&str, &str)], f: impl FnOnce() -> T) -> T {
    let prev: Vec<Option<String>> = env.iter().map(|(k, _)| std::env::var(k).ok()).collect();
    for (k, v) in env { set_env(k, Some(v)); }
    let r = f();
    for ((k, _), p) in env.iter().zip(prev) { set_env(k, p.as_deref()); }
    r
}

/// Device span per call (main-queue stamp kernels around `iters` calls), us.
fn dev_us(gpu: &GpuDevice, iters: usize, warm: usize, f: &mut dyn FnMut(usize)) -> f64 {
    for c in 0..warm { f(c); }
    gpu.sync();
    let _ = prefetch_test::times(1, 16);
    assert_eq!(prefetch_test::stamp(), 0, "stamp");
    for i in 0..iters { f(i); }
    assert_eq!(prefetch_test::stamp(), 0, "stamp");
    gpu.sync();
    let st = prefetch_test::times(1, 16).expect("stamp times");
    assert_eq!(st.len(), 2, "two stamps");
    (st[1].0.saturating_sub(st[0].1)) as f64 / 1e3 / iters as f64
}

/// Row selections for m rows over 16 experts: "distinct", "partial" (row r keeps 6 of row 0's
/// experts at rotated positions), "full" (every row = row 0's set, permuted).
fn selections(m: usize, kind: &str) -> Vec<Vec<usize>> {
    let base: Vec<usize> = vec![15, 0, 3, 7, 9, 11, 12, 13, 14, 2];
    (0..m).map(|r| {
        if r == 0 { return base.clone(); }
        match kind {
            "full" => (0..TOPK).map(|j| base[(j + 3 * r) % TOPK]).collect(),
            "partial" => {
                let mut v: Vec<usize> = (0..6).map(|j| base[(j + r) % TOPK]).collect();
                let extra = [1usize, 4, 5, 6, 8, 10];
                v.extend((0..4).map(|j| extra[(j + r) % 6]));
                v.rotate_left(r % TOPK);
                v
            }
            _ => (0..TOPK).map(|j| (base[j] + 1 + r) % 16).collect::<Vec<_>>(),
        }
    }).collect()
}

/// Down-call harness: slot pointer table, input rows, sentinel-filled output.
struct Down<'a> {
    gpu: &'a GpuDevice,
    dx: DeviceBuffer<f32>,
    dout: DeviceBuffer<f32>,
    n_out: usize,
}
const SENT: u32 = 0x7F80_00A5;
impl<'a> Down<'a> {
    fn run(&self, ptrs: &[u64], n_batch: usize, m: usize, x_off: usize) -> Vec<f32> {
        let dp = upload(self.gpu, ptrs);
        self.dout.copy_from_host(&vec![f32::from_bits(SENT); self.n_out]).unwrap();
        let rc = unsafe {
            scattered(dp.as_ptr() as *const *const u8, self.dx.as_ptr().add(x_off * N_FF), self.dout.as_mut_ptr(),
                HID as i32, N_FF as i32, n_batch as i32, m as i32)
        };
        assert_eq!(rc, 0, "scattered rc");
        self.gpu.sync();
        let mut h = vec![0f32; self.n_out];
        self.dout.copy_to_host(&mut h).unwrap();
        let ns = n_batch * m;
        assert!(h[ns * HID..].iter().all(|v| v.to_bits() == SENT), "wrote past slot {ns}");
        h.truncate(ns * HID);
        h
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qd2_rt2_bit_equal() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    if cfg!(windows) {
        println!("QD2-BITEQ BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (proven on Linux only)");
        return;
    }
    let _env = EnvGuard::take();
    let mut rng = Rng::new(0x0D2);
    const NS: usize = 16;
    const MAXS: usize = 8 * TOPK;
    // Table with 2 spare bytes: base + 0 (aligned) and base + 2 (2-byte misaligned, gather path).
    let tab_h = gen_q2(&mut rng, NS * EXP_B);
    let mut tab2 = vec![0u8; NS * EXP_B + 2];
    tab2[2..].copy_from_slice(&tab_h);
    let dtab = upload(&gpu, &tab_h);
    let dtab2 = upload(&gpu, &tab2);
    let base = dtab.as_ptr() as u64;
    let base2 = dtab2.as_ptr() as u64 + 2;
    let x = rng.f32s(MAXS * N_FF);
    let dn = Down { gpu: &gpu, dx: upload(&gpu, &x), dout: gpu.alloc::<f32>((MAXS + 1) * HID).unwrap(), n_out: (MAXS + 1) * HID };
    let ptrs = |b: u64, sel: &[Vec<usize>]| -> Vec<u64> { sel.iter().flatten().map(|&e| b + (e * EXP_B) as u64).collect() };
    let qd2_variants: [&[(&str, &str)]; 2] = [&[], &[("LAIATH_QD2_R", "4")]];
    let mut n_checked = 0usize;

    // (a) decode slots: n_batch = 10, m = 1.
    let p0 = ptrs(base, &selections(1, "distinct"));
    let kd12 = with_env(&[("LAIATH_QD2", "0")], || dn.run(&p0, TOPK, 1, 0));
    assert!(kd12.iter().all(|v| v.is_finite()), "KD-12 decode non-finite");
    for env in qd2_variants {
        let q = with_env(env, || dn.run(&p0, TOPK, 1, 0));
        assert_bits(&q, &kd12, &format!("decode QD2 {env:?} != KD-12"));
        n_checked += q.len();
    }
    // (b) verify rows: n_batch = 1, m = rows * 10, vs KD-12 and vs the decode call per row.
    for m in [1usize, 2, 3, 4, 5, 8] {
        for kind in ["distinct", "partial", "full"] {
            if m == 1 && kind != "distinct" { continue; }
            let sel = selections(m, kind);
            let mk = m * TOPK;
            let p = ptrs(base, &sel);
            let kd = with_env(&[("LAIATH_QD2", "0")], || dn.run(&p, 1, mk, 0));
            let mut dec = Vec::with_capacity(mk * HID);
            for r in 0..m {
                dec.extend(dn.run(&p[r * TOPK..(r + 1) * TOPK], TOPK, 1, r * TOPK));
            }
            assert_bits(&dec, &kd, &format!("m={m} {kind}: per-row decode (QD2) != KD-12 rows"));
            for env in qd2_variants {
                let q = with_env(env, || dn.run(&p, 1, mk, 0));
                assert_bits(&q, &kd, &format!("rows m={m} {kind} QD2 {env:?} != KD-12 / decode"));
                n_checked += q.len();
            }
            // Misaligned slot bases (u16 gather path).
            let pm = ptrs(base2, &sel);
            let km = with_env(&[("LAIATH_QD2", "0")], || dn.run(&pm, 1, mk, 0));
            assert_bits(&km, &kd, &format!("m={m} {kind}: misaligned KD-12 != aligned"));
            for env in qd2_variants {
                let q = with_env(env, || dn.run(&pm, 1, mk, 0));
                assert_bits(&q, &kd, &format!("misaligned rows m={m} {kind} QD2 {env:?} != KD-12"));
            }
            if m == 3 && kind == "partial" {
                r2r_util::assert_r2r_bitexact(8, || f32_bytes(&dn.run(&p, 1, mk, 0)));
                let mut worst = 1f64;
                let mut wrow = vec![0f32; N_FF];
                for slot in [0usize, 7, 13, 22, 29] {
                    let e = sel[slot / TOPK][slot % TOPK];
                    let xs = &x[slot * N_FF..(slot + 1) * N_FF];
                    let (mut gg, mut rr, mut gr) = (0f64, 0f64, 0f64);
                    for n in 0..HID {
                        let o = e * EXP_B + n * ROW_B;
                        dequant_row(42, &tab_h[o..o + ROW_B], &mut wrow).unwrap();
                        let rv: f64 = wrow.iter().zip(xs).map(|(&a, &b)| a as f64 * b as f64).sum();
                        let gv = kd[slot * HID + n] as f64;
                        gg += gv * gv;
                        rr += rv * rv;
                        gr += gv * rv;
                    }
                    let cos = gr / (gg.sqrt() * rr.sqrt()).max(1e-300);
                    assert!(cos >= 0.9999, "slot {slot}: cosine {cos:.6} vs CPU oracle");
                    worst = worst.min(cos);
                }
                println!("  QD2 rows m=3 partial: R2R 8 runs bit-exact, worst oracle cosine {worst:.8}");
            }
        }
    }
    // (c) null slots (m = 6 rows): +0, the rest == KD-12.
    {
        let m = 6usize;
        let mk = m * TOPK;
        let mut p = ptrs(base, &selections(m, "partial"));
        let nulls = [0usize, 10, 14, 21, 33, 47, 55, 59];
        for &s in &nulls { p[s] = 0; }
        let kd = with_env(&[("LAIATH_QD2", "0")], || dn.run(&p, 1, mk, 0));
        for env in qd2_variants {
            let q = with_env(env, || dn.run(&p, 1, mk, 0));
            assert_bits(&q, &kd, &format!("null slots QD2 {env:?} != KD-12"));
        }
        for &s in &nulls {
            assert!(kd[s * HID..(s + 1) * HID].iter().all(|v| v.to_bits() == 0), "null slot {s} not +0");
        }
        n_checked += mk * HID;
    }
    println!("QD2-BITEQ checked_outputs={n_checked}");

    // ---- RT2 router.
    let mut n_rt = 0usize;
    for (nrows, ncols) in [(N_EXP + 1, HID), (N_EXP, HID), (40, 2000)] {
        let w = rng.f32s(nrows * ncols);
        let xr = rng.f32s(8 * ncols);
        let (dw, dxr) = (upload(&gpu, &w), upload(&gpu, &xr));
        let dout = gpu.alloc::<f32>(9 * nrows).unwrap();
        let run = |m: usize, new: bool| -> Vec<f32> {
            dout.copy_from_host(&vec![f32::from_bits(SENT); 9 * nrows]).unwrap();
            let rc = unsafe {
                if new { rt2(dw.as_ptr(), dxr.as_ptr(), dout.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) }
                else { batched_old(dw.as_ptr(), dxr.as_ptr(), dout.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) }
            };
            assert_eq!(rc, 0, "router rc");
            gpu.sync();
            let mut h = vec![0f32; 9 * nrows];
            dout.copy_to_host(&mut h).unwrap();
            assert!(h[m * nrows..].iter().all(|v| v.to_bits() == SENT), "router wrote past row {m}");
            h.truncate(m * nrows);
            h
        };
        for m in 1..=8usize {
            let old = run(m, false);
            if m == 1 && std::env::var("QD2_DIAG").is_ok() {
                // Emulate the SYCL lane chains: fused (mul_add) vs separate mul + add, then the butterfly.
                let emu = |fused: bool, r: usize| -> f32 {
                    let mut s = [0f32; 16];
                    for (l, sl) in s.iter_mut().enumerate() {
                        let mut j = l;
                        while j < ncols {
                            *sl = if fused { w[r * ncols + j].mul_add(xr[j], *sl) } else { *sl + w[r * ncols + j] * xr[j] };
                            j += 16;
                        }
                    }
                    let a: Vec<f32> = (0..8).map(|i| s[i] + s[i + 8]).collect();
                    let b: Vec<f32> = (0..4).map(|i| a[i] + a[i + 4]).collect();
                    (b[0] + b[2]) + (b[1] + b[3])
                };
                let nr = nrows.min(64);
                let f = (0..nr).filter(|&r| emu(true, r).to_bits() == old[r].to_bits()).count();
                let u = (0..nr).filter(|&r| emu(false, r).to_bits() == old[r].to_bits()).count();
                let nw = run(m, true);
                let f2 = (0..nr).filter(|&r| emu(true, r).to_bits() == nw[r].to_bits()).count();
                let u2 = (0..nr).filter(|&r| emu(false, r).to_bits() == nw[r].to_bits()).count();
                println!("QD2-DIAG router {nrows}x{ncols}: old fused={f}/{nr} unfused={u}/{nr}; rt2 fused={f2}/{nr} unfused={u2}/{nr}");
            }
            for env in [vec![], vec![("LAIATH_RT2_RT", "2")], vec![("LAIATH_RT2_RT", "4")], vec![("LAIATH_RT2", "0")]] {
                let nw = with_env(&env, || run(m, true));
                assert_bits(&nw, &old, &format!("router {nrows}x{ncols} M={m} RT2 {env:?} != matvec_f32_batched"));
                n_rt += nw.len();
            }
            if m == 3 && nrows == N_EXP + 1 {
                let mut worst = 1f64;
                for t in 0..m {
                    let (mut gg, mut rr, mut gr) = (0f64, 0f64, 0f64);
                    for r in 0..nrows {
                        let rv: f64 = (0..ncols).map(|j| w[r * ncols + j] as f64 * xr[t * ncols + j] as f64).sum();
                        let gv = old[t * nrows + r] as f64;
                        gg += gv * gv;
                        rr += rv * rv;
                        gr += gv * rv;
                    }
                    worst = worst.min(gr / (gg.sqrt() * rr.sqrt()).max(1e-300));
                }
                assert!(worst >= 0.9999, "router oracle cosine {worst:.6}");
                println!("  RT2 router 513x2560 M=3: worst oracle cosine {worst:.8}");
            }
        }
    }
    println!("RT2-BITEQ checked_outputs={n_rt}");

    // ---- top-k rows vs per-row decode top-k.
    for stride in [N_EXP + 1, N_EXP] {
        let mut lg = rng.f32s(5 * stride);
        // ties (exact duplicates around the top) and one NaN in row 2
        for r in 0..5 {
            let v = lg[r * stride + 3];
            lg[r * stride + 17] = v;
            lg[r * stride + 400] = 2.5;
            lg[r * stride + 401] = 2.5;
        }
        lg[2 * stride + 9] = f32::NAN;
        let dl = upload(&gpu, &lg);
        let (di, dwt) = (gpu.alloc::<i32>(6 * TOPK).unwrap(), gpu.alloc::<f32>(6 * TOPK).unwrap());
        for m in 1..=5usize {
            let mut ref_i = vec![0i32; m * TOPK];
            let mut ref_w = vec![0f32; m * TOPK];
            for r in 0..m {
                let rc = unsafe {
                    laiath_top_k_softmax(dl.as_ptr().add(r * stride), di.as_mut_ptr().add(r * TOPK), dwt.as_mut_ptr().add(r * TOPK),
                        N_EXP as i32, TOPK as i32)
                };
                assert_eq!(rc, 0);
            }
            gpu.sync();
            let mut hi = vec![0i32; 6 * TOPK];
            let mut hw = vec![0f32; 6 * TOPK];
            di.copy_to_host(&mut hi).unwrap();
            dwt.copy_to_host(&mut hw).unwrap();
            ref_i.copy_from_slice(&hi[..m * TOPK]);
            ref_w.copy_from_slice(&hw[..m * TOPK]);
            for env in [vec![], vec![("LAIATH_RT2", "0")]] {
                di.copy_from_host(&vec![-7i32; 6 * TOPK]).unwrap();
                dwt.copy_from_host(&vec![f32::from_bits(SENT); 6 * TOPK]).unwrap();
                let rc = with_env(&env, || unsafe {
                    laiath_top_k_softmax_rows(dl.as_ptr(), stride as i32, di.as_mut_ptr(), dwt.as_mut_ptr(), N_EXP as i32, TOPK as i32, m as i32)
                });
                assert_eq!(rc, 0);
                gpu.sync();
                di.copy_to_host(&mut hi).unwrap();
                dwt.copy_to_host(&mut hw).unwrap();
                assert_eq!(&hi[..m * TOPK], &ref_i[..], "top-k rows m={m} stride={stride} {env:?}: indices != decode");
                assert_bits(&hw[..m * TOPK], &ref_w, &format!("top-k rows m={m} stride={stride} {env:?}: weights != decode"));
                assert!(hi[m * TOPK..].iter().all(|&v| v == -7), "top-k rows wrote past row {m}");
            }
        }
    }
    println!("  top-k rows m=1..5 stride 513/512 (ties, NaN) == per-row decode top-k");
    println!("*** PASS qd2 == KD-12 == decode rows, rt2 router == matvec_f32_batched, top-k rows == decode ***");
}

/// Per-call device time old vs new. Down: 1024 VRAM slots of the served stride 1511424 B (down
/// matrix at the slot start), rotated so no call's weights stay L2-resident; AR = 10 distinct slots
/// (n_batch 10, m 1); verify m = 2 / 3 rows (n_batch 1) with D distinct experts among m * 10 slots.
/// `l2` = the same 10 experts every call. GB/s = distinct experts' bytes / time. Router: 48 distinct
/// 513 x 2560 f32 matrices rotated (5.25 MB each); top-k: m launches vs one rows launch.
#[laiath_test_macros::laiath_test(
    wl="PERF-SWEEP", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn qd2_rt2_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    if cfg!(windows) {
        println!("QD2-BENCH BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv");
        return;
    }
    let _env = EnvGuard::take();
    const SLOT: usize = 1_511_424;
    const NV: usize = 1024;
    const SETS: usize = 40;
    const ITERS: usize = 160;
    let mut rng = Rng::new(0xB2D);
    let vtab = gpu.alloc::<u8>(NV * SLOT).expect("slot table");
    let tmpl: Vec<Vec<u8>> = (0..16).map(|_| gen_q2(&mut rng, EXP_B)).collect();
    for s in 0..NV {
        let dst: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, EXP_B);
        dst.copy_from_host(&tmpl[s % 16]).unwrap();
    }
    let vb = vtab.as_ptr() as u64;
    let dx = upload(&gpu, &rng.f32s(8 * TOPK * N_FF));
    let out = gpu.alloc::<f32>(8 * TOPK * HID).unwrap();
    let cases: [(&str, usize, usize); 7] =
        [("ar", 1, 10), ("l2", 1, 10), ("m2d20", 2, 20), ("m2d15", 2, 15), ("m3d30", 3, 30), ("m3d24", 3, 24), ("m3d15", 3, 15)];
    for &(label, m, distinct) in &cases {
        let mk = m * TOPK;
        let mut sets = Vec::new();
        for c in 0..SETS {
            let cc = if label == "l2" { 0 } else { c };
            let uniq: Vec<u64> = (0..distinct).map(|i| vb + (((cc * 30 + i) * 37 % NV) * SLOT) as u64).collect();
            let mut g = vec![0u64; mk];
            for p in 0..mk {
                g[p] = if p < distinct { uniq[p] } else { uniq[(p - distinct + 3 * (p / TOPK)) % TOPK] };
            }
            for r in 0..m {
                let row = &mut g[r * TOPK..(r + 1) * TOPK];
                let mut seen = std::collections::HashSet::new();
                for v in row.iter_mut() {
                    if !seen.insert(*v) {
                        *v = vb + (((cc * 30 + 600 + r) * 37 % NV) * SLOT) as u64;
                        seen.insert(*v);
                    }
                }
            }
            let n_uniq = { let mut s = g.clone(); s.sort(); s.dedup(); s.len() };
            sets.push((upload(&gpu, &g), n_uniq));
        }
        let n_uniq = sets[0].1;
        let (nb, mm) = if m == 1 { (TOPK, 1) } else { (1, mk) };
        let mut call = |c: usize| {
            let s = &sets[c % SETS];
            let rc = unsafe {
                scattered(s.0.as_ptr() as *const *const u8, dx.as_ptr(), out.as_mut_ptr(), HID as i32, N_FF as i32, nb as i32, mm as i32)
            };
            assert_eq!(rc, 0);
        };
        let bytes = (n_uniq * EXP_B) as f64;
        let kd = with_env(&[("LAIATH_QD2", "0")], || dev_us(&gpu, ITERS, SETS, &mut call));
        let q8 = dev_us(&gpu, ITERS, SETS, &mut call);
        let q4 = with_env(&[("LAIATH_QD2_R", "4")], || dev_us(&gpu, ITERS, SETS, &mut call));
        println!("QD2-BENCH case={label} m={m} distinct={n_uniq} kd12_us={kd:.1} kd12_GBps={:.1} qd2r8_us={q8:.1} qd2r8_GBps={:.1} x{:.2} qd2r4_us={q4:.1} qd2r4_GBps={:.1} x{:.2}",
                 bytes / kd / 1e3, bytes / q8 / 1e3, kd / q8, bytes / q4 / 1e3, kd / q4);
    }
    // Router.
    const NL: usize = 48;
    let rr = N_EXP + 1;
    let rw: Vec<DeviceBuffer<f32>> = (0..NL).map(|_| upload(&gpu, &rng.f32s(rr * HID))).collect();
    let rx = upload(&gpu, &rng.f32s(8 * HID));
    let rlog = gpu.alloc::<f32>(8 * rr).unwrap();
    for m in [1usize, 2, 3, 5] {
        let bytes = (rr * HID * 4) as f64;
        let mut call_old = |c: usize| {
            let rc = unsafe { batched_old(rw[c % NL].as_ptr(), rx.as_ptr(), rlog.as_mut_ptr(), m as i32, rr as i32, HID as i32) };
            assert_eq!(rc, 0);
        };
        let old = dev_us(&gpu, ITERS, NL, &mut call_old);
        let mut call_new = |c: usize| {
            let rc = unsafe { rt2(rw[c % NL].as_ptr(), rx.as_ptr(), rlog.as_mut_ptr(), m as i32, rr as i32, HID as i32) };
            assert_eq!(rc, 0);
        };
        let mut line = format!("RT2-BENCH router m={m} old_us={old:.1} old_GBps={:.1}", bytes / old / 1e3);
        for rt in ["1", "2", "4"] {
            let us = with_env(&[("LAIATH_RT2_RT", rt)], || dev_us(&gpu, ITERS, NL, &mut call_new));
            line += &format!(" rt2_rt{rt}_us={us:.1} rt2_rt{rt}_GBps={:.1} x{:.2}", bytes / us / 1e3, old / us);
        }
        println!("{line}");
    }
    // top-k: m per-row launches vs one rows launch.
    let (ti, tw) = (gpu.alloc::<i32>(8 * TOPK).unwrap(), gpu.alloc::<f32>(8 * TOPK).unwrap());
    for m in [1usize, 2, 3, 5] {
        let mut per_row = |_: usize| {
            for r in 0..m {
                let rc = unsafe {
                    laiath_top_k_softmax(rlog.as_ptr().add(r * rr), ti.as_mut_ptr().add(r * TOPK), tw.as_mut_ptr().add(r * TOPK), N_EXP as i32, TOPK as i32)
                };
                assert_eq!(rc, 0);
            }
        };
        let a = dev_us(&gpu, ITERS, 8, &mut per_row);
        let mut rows1 = |_: usize| {
            let rc = unsafe { laiath_top_k_softmax_rows(rlog.as_ptr(), rr as i32, ti.as_mut_ptr(), tw.as_mut_ptr(), N_EXP as i32, TOPK as i32, m as i32) };
            assert_eq!(rc, 0);
        };
        let b = dev_us(&gpu, ITERS, 8, &mut rows1);
        println!("RT2-BENCH topk m={m} per_row_us={a:.1} rows_us={b:.1} x{:.2}", a / b);
    }
    reset_env();
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
