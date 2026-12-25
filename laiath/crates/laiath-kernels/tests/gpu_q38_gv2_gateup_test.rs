// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GV2 grouped gate/up + SwiGLU (task 12-11-qwen38-flash-iq2-mtp, perf round; rank-1 hotspot
//! `IqMoeGateUpSwigluKernel`). GV2 serves `laiath_esimd_moe_gate_up_swiglu_iq_grouped` (chunk
//! contract) and the new m-row verify entry `laiath_esimd_moe_gate_up_swiglu_iq_rows` (cross-row
//! expert dedup on the device); `LAIATH_GU2=0` (read per call) selects the K2 kernel.
//!
//! Contract proved here (MTP == AR byte equality depends on it):
//!   - GV2 == K2 bit-exact for the decode chunks `{i, 0, i, 1}`, chunks on x row r, nt > 1 chunks
//!     (nt = 5 and nt = 11 > the 8-token tile), RGW in {8, 16, 32}; and on a 40 x 768 shape (odd
//!     block count, partial work-group) with 4-byte aligned and 2-byte misaligned slot pointers
//!     (the byte-gather load path);
//!   - rows entry output row p = r * k + j == the K2 decode entry's row j over x row r (the AR
//!     reference) bit-exact, for m = 1..=5 and m = 8 with no / partial / full cross-row sharing;
//!     rows past m * k untouched; null slots -> +0; run-to-run bit-exact (8 runs);
//!   - per row vs the CPU oracle (`dequant_row` f32 weights, f64 dots): cosine >= 0.9999.
//! `gv2_bw_probe` measures the card's streaming bandwidth (roofline), `gv2_gateup_bench` the
//! per-call device time (main-queue stamp kernels) of K2 vs GV2 at the qwen4exp shape
//! (640 x 2560, top-10, served slot stride) for AR and m = 2 / 3 with a stated distinct-expert count.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise). GV2 == K2 is proven on LINUX ONLY: the
//! K2/GV2 toggle is an in-process `set_var` of `LAIATH_GU2`, which does not reach the kernel DLL's
//! getenv on Windows, so there the toggling tests print `BLOCKED platform=windows` and return
//! (they prove nothing on Windows). Every test that sets a variable holds `EnvGuard` (one process
//! mutex + reset on drop), so the toggles cannot race even without `--test-threads=1`.
//! `gv2_bw_probe` / `gv2_gateup_bench` are measurements (rc asserts only, > 2 GB of VRAM): suite
//! Nightly, wl PERF-SWEEP.
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_q38_gv2_gateup_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq2::{
    laiath_esimd_moe_gate_up_swiglu_iq_grouped as grouped, laiath_esimd_moe_gate_up_swiglu_iq_rows as rows,
};
use laiath_kernels::gpu::{prefetch_test, DeviceBuffer, GpuDevice};
use laiath_model::dequant_ref::dequant_row;

const QK: usize = 256;
const N_FF: usize = 640;
const HID: usize = 2560;
const TOPK: usize = 10;
/// (ggml id, name, block bytes)
const IQ_FORMATS: [(u32, &str, usize); 3] = [(22, "IQ2_S", 82), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)];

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
    fn f16_bits(&mut self) -> u16 {
        let e = 8 + (self.next() % 5) as u16;
        let m = (self.next() & 0x3FF) as u16;
        let s = ((self.next() & 1) as u16) << 15;
        s | (e << 10) | m
    }
}

/// Random IQ blocks with a finite normal fp16 super-block scale.
fn gen_iq(rng: &mut Rng, dtype: u32, bb: usize, nrows: usize, ncols: usize) -> Vec<u8> {
    let mut w = vec![0u8; nrows * ncols / QK * bb];
    for blk in w.chunks_mut(bb) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        let d = rng.f16_bits();
        if dtype == 29 {
            for i in 0..4 {
                let o = 48 + 2 * i;
                let sc = u16::from_le_bytes([blk[o], blk[o + 1]]);
                let nib = (d >> (4 * i)) & 0xF;
                blk[o..o + 2].copy_from_slice(&((sc & 0x0FFF) | (nib << 12)).to_le_bytes());
            }
        } else {
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
    }
    w
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() { d.copy_from_host(v).unwrap(); }
    d
}

#[allow(unused_unsafe)]
fn set_env(k: &str, v: Option<&str>) {
    // SAFETY: single-threaded test (--test-threads=1); the kernel entries read these per call.
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

fn reset_env() {
    for k in ["LAIATH_GU2", "LAIATH_GU2_RGW", "LAIATH_KD12_GU"] { set_env(k, None); }
}

/// Serialises the tests that set kernel env knobs and restores the defaults on drop (also on panic).
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
struct EnvGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl EnvGuard {
    fn take() -> Self {
        let g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_env();
        EnvGuard(g)
    }
}
impl Drop for EnvGuard {
    fn drop(&mut self) { reset_env(); }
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

/// Roofline probe on this card: `laiath_esimd_add` (2 reads + 1 write per element) and
/// `laiath_esimd_swiglu` (same traffic) over 64 Mi f32 per operand (256 MiB each, far past L2),
/// device-only USM. Prints GB/s of the bytes moved. Asserts rc only.
#[laiath_test_macros::laiath_test(
    wl="PERF-SWEEP", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn gv2_bw_probe() {
    use laiath_kernels::elementwise::{laiath_esimd_add, laiath_esimd_swiglu};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N: usize = 64 << 20;
    let a = gpu.alloc_device_only::<f32>(N).expect("a");
    let b = gpu.alloc_device_only::<f32>(N).expect("b");
    let c = gpu.alloc_device_only::<f32>(N).expect("c");
    // Random operands: a constant fill would be served compressed (Xe2 lossless memory compression
    // measured 1.87 TB/s on a 0.5 fill), which is not the streaming rate of incompressible weights.
    let mut rng = Rng::new(0xB70);
    let ah = rng.f32s(N);
    let bh = rng.f32s(N);
    a.copy_from_host(&ah).unwrap();
    b.copy_from_host(&bh).unwrap();
    let bytes = (3 * N * 4) as f64;
    for (name, f) in [
        ("esimd_add", laiath_esimd_add as unsafe fn(*const f32, *const f32, *mut f32, i32) -> i32),
        ("esimd_swiglu", laiath_esimd_swiglu as unsafe fn(*const f32, *const f32, *mut f32, i32) -> i32),
    ] {
        let mut call = |_: usize| {
            assert_eq!(unsafe { f(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), N as i32) }, 0, "{name} rc");
        };
        let us = dev_us(&gpu, 10, 2, &mut call);
        gpu.sync();
        let t = std::time::Instant::now();
        for i in 0..10 { call(i); }
        gpu.sync();
        let wall = t.elapsed().as_secs_f64() * 1e6 / 10.0;
        // Output check: every element written (add: 1.0; swiglu: silu(0.5) * 0.5).
        let mut h = vec![0f32; N];
        c.copy_to_host(&mut h).unwrap();
        let bad = (0..N).step_by(4099).filter(|&i| {
            let want = if name == "esimd_add" { ah[i] + bh[i] } else { ah[i] / (1.0 + (-ah[i]).exp()) * bh[i] };
            (h[i] - want).abs() > 1e-4 * (1.0 + want.abs())
        }).count();
        println!("GV2-BW probe={name} n={N} dev_us={us:.1} wall_us={wall:.1} GBps_dev={:.1} GBps_wall={:.1} (2R+1W) bad_elems={bad}",
                 bytes / us / 1e3, bytes / wall / 1e3);
    }
}

/// Fixture: `n_slots` experts (gate | up per slot) of one dtype in VRAM, x rows, outputs.
struct Fix {
    gp: Vec<u64>,
    up: Vec<u64>,
    _tab: DeviceBuffer<u8>,
    table: Vec<u8>,
    g_len: usize,
}

fn fixture(gpu: &GpuDevice, rng: &mut Rng, dtype: u32, bb: usize, n_slots: usize) -> Fix {
    let g_len = N_FF * HID / QK * bb;
    let mut table = Vec::with_capacity(n_slots * 2 * g_len);
    for _ in 0..2 * n_slots { table.extend(gen_iq(rng, dtype, bb, N_FF, HID)); }
    let tab = upload(gpu, &table);
    let base = tab.as_ptr() as u64;
    let gp: Vec<u64> = (0..n_slots).map(|s| base + (2 * s * g_len) as u64).collect();
    let up: Vec<u64> = gp.iter().map(|&p| p + g_len as u64).collect();
    Fix { gp, up, _tab: tab, table, g_len }
}

/// Verify-row slot table: row r selects `sel[r][j]` (fixture slot ids).
fn rows_ptrs(f: &Fix, sel: &[Vec<usize>]) -> (Vec<u64>, Vec<u64>) {
    let g = sel.iter().flat_map(|r| r.iter().map(|&s| f.gp[s])).collect();
    let u = sel.iter().flat_map(|r| r.iter().map(|&s| f.up[s])).collect();
    (g, u)
}

/// Row selections for m rows over 16 fixture slots: "distinct" (no slot shared), "partial" (row r
/// keeps 6 of row 0's experts at rotated positions), "full" (every row = row 0's set, permuted).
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

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gv2_bit_equal_to_k2_and_decode() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    if cfg!(windows) {
        println!("GV2-BITEQ BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (GV2 == K2 is proven on Linux only)");
        return;
    }
    let _env = EnvGuard::take();
    const MX: usize = 11; // x rows (nt = 11 chunk)
    let mut rng = Rng::new(0x6202);
    let x = rng.f32s(MX * HID);
    let dx = upload(&gpu, &x);
    let n_out = (8 * TOPK + 1) * N_FF; // m = 8 rows + one guard row
    let sentinel = f32::from_bits(0x7F80_00A5);
    let dout = upload(&gpu, &vec![sentinel; n_out]);
    let dch = gpu.alloc::<i32>(4 * 8 * TOPK).unwrap();
    let read = |len: usize| -> Vec<f32> {
        gpu.sync();
        let mut h = vec![0f32; len];
        dout.copy_to_host(&mut h).unwrap();
        h
    };
    let clear = || dout.copy_from_host(&vec![sentinel; n_out]).unwrap();
    let mut n_checked = 0usize;
    for &(dtype, name, bb) in &IQ_FORMATS {
        let f = fixture(&gpu, &mut rng, dtype, bb, 16);
        // --- chunk contract: K2 vs GV2 for several chunk tables and launch shapes.
        let base_sel = selections(1, "distinct").remove(0);
        let (g1, u1) = rows_ptrs(&f, &[base_sel.clone()]);
        let (dg1, du1) = (upload(&gpu, &g1), upload(&gpu, &u1));
        let tables: Vec<(&str, Vec<i32>)> = vec![
            ("decode", (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect()),
            ("xrow7", (0..TOPK as i32).flat_map(|i| [i, 7, i, 1]).collect()),
            ("nt5", (0..TOPK as i32).flat_map(|i| [i, 1, 5 * i, 5]).collect()),
            ("nt11", (0..4i32).flat_map(|i| [i, 0, 11 * i, 11]).collect()),
        ];
        for (tname, ch) in &tables {
            let n_chunks = ch.len() / 4;
            let out_rows = ch.chunks(4).map(|c| (c[2] + c[3]) as usize).max().unwrap();
            dch.copy_from_host(ch).unwrap();
            let run = |env: &[(&str, Option<&str>)]| -> Vec<f32> {
                for (k, v) in env { set_env(k, *v); }
                clear();
                let rc = unsafe {
                    grouped(dtype as i32, dg1.as_ptr() as *const *const u8, du1.as_ptr() as *const *const u8,
                        dch.as_ptr(), n_chunks as i32, dx.as_ptr(), dout.as_mut_ptr(), N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0, "{name} {tname} rc");
                let h = read(n_out);
                reset_env();
                h
            };
            let k2 = run(&[("LAIATH_GU2", Some("0"))]);
            assert!(k2[..out_rows * N_FF].iter().all(|v| v.is_finite()), "{name} {tname}: K2 non-finite");
            for env in [
                vec![],
                vec![("LAIATH_GU2_RGW", Some("8"))],
                vec![("LAIATH_GU2_RGW", Some("32"))],
            ] {
                let gv = run(&env);
                assert_eq!(f32_bytes(&gv), f32_bytes(&k2), "{name} {tname} GV2 {env:?} != K2 (incl. untouched rows)");
                n_checked += out_rows * N_FF;
            }
        }
        // --- rows entry vs the K2 decode entry per (row, slot), the AR reference.
        for m in [1usize, 2, 3, 4, 5, 8] {
            for kind in ["distinct", "partial", "full"] {
                if m == 1 && kind != "distinct" { continue; }
                let sel = selections(m, kind);
                let mk = m * TOPK;
                // AR reference: per row r, the decode entry (K2) over x row r with that row's slots.
                let mut refv = vec![0f32; mk * N_FF];
                let dec: Vec<i32> = (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect();
                dch.copy_from_host(&dec).unwrap();
                for (r, row) in sel.iter().enumerate() {
                    let (g, u) = rows_ptrs(&f, std::slice::from_ref(row));
                    let (dg, du) = (upload(&gpu, &g), upload(&gpu, &u));
                    set_env("LAIATH_GU2", Some("0"));
                    clear();
                    let rc = unsafe {
                        grouped(dtype as i32, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8,
                            dch.as_ptr(), TOPK as i32, dx.as_ptr().add(r * HID), dout.as_mut_ptr(), N_FF as i32, HID as i32)
                    };
                    reset_env();
                    assert_eq!(rc, 0);
                    refv[r * TOPK * N_FF..(r + 1) * TOPK * N_FF].copy_from_slice(&read(TOPK * N_FF));
                }
                let (g, u) = rows_ptrs(&f, &sel);
                let (dg, du) = (upload(&gpu, &g), upload(&gpu, &u));
                let vch: Vec<i32> = (0..mk as i32).flat_map(|p| [p, p / TOPK as i32, p, 1]).collect();
                dch.copy_from_host(&vch).unwrap();
                let run_rows = || -> Vec<f32> {
                    clear();
                    let rc = unsafe {
                        rows(dtype as i32, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8,
                            dch.as_ptr(), m as i32, TOPK as i32, dx.as_ptr(), dout.as_mut_ptr(), N_FF as i32, HID as i32)
                    };
                    assert_eq!(rc, 0, "{name} rows m={m} {kind} rc");
                    read(n_out)
                };
                for env in [vec![], vec![("LAIATH_GU2_RGW", Some("32"))], vec![("LAIATH_GU2", Some("0"))]] {
                    for (k, v) in &env { set_env(k, *v); }
                    let h = run_rows();
                    reset_env();
                    assert_eq!(f32_bytes(&h[..mk * N_FF]), f32_bytes(&refv),
                               "{name} rows m={m} {kind} {env:?}: not bit-equal to the per-row decode entry");
                    assert!(h[mk * N_FF..].iter().all(|v| v.to_bits() == sentinel.to_bits()),
                            "{name} rows m={m} {kind}: wrote past row m*k");
                    n_checked += mk * N_FF;
                }
                if m == 3 && kind == "partial" {
                    r2r_util::assert_r2r_bitexact(8, || f32_bytes(&run_rows()[..mk * N_FF]));
                    // CPU oracle on a few output rows per slot.
                    let mut worst = 1f64;
                    for p in [0usize, 7, 13, 22, 29] {
                        let (r, j) = (p / TOPK, p % TOPK);
                        let s = sel[r][j];
                        let off = 2 * s * f.g_len;
                        let rb = f.g_len / N_FF;
                        let xr = &x[r * HID..(r + 1) * HID];
                        let (mut gg, mut rr, mut gr) = (0f64, 0f64, 0f64);
                        let mut wg = vec![0f32; HID];
                        let mut wu = vec![0f32; HID];
                        for n in 0..N_FF {
                            dequant_row(dtype, &f.table[off + n * rb..off + (n + 1) * rb], &mut wg).unwrap();
                            dequant_row(dtype, &f.table[off + f.g_len + n * rb..off + f.g_len + (n + 1) * rb], &mut wu).unwrap();
                            let gd: f64 = wg.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                            let ud: f64 = wu.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                            let rv = gd / (1.0 + (-gd).exp()) * ud;
                            let gv = refv[p * N_FF + n] as f64;
                            gg += gv * gv;
                            rr += rv * rv;
                            gr += gv * rv;
                        }
                        let cos = gr / (gg.sqrt() * rr.sqrt()).max(1e-300);
                        assert!(cos >= 0.9999, "{name} slot {p}: cosine {cos:.6} < 0.9999 vs CPU oracle");
                        worst = worst.min(cos);
                    }
                    println!("  {name} rows m=3 partial: R2R 8 runs bit-exact, worst oracle cosine {worst:.8}");
                }
            }
        }
        // Null slots in rows mode (m = 6, k = 10): 11 unresolved slots (gate null, up null, both null,
        // as the table resolve writes for idx < 0) across rows 1..5 -> each such row +0 (written, not
        // left stale: the output is pre-filled with a sentinel); every other row == the decode entry
        // over that row's slots (the AR path; its null slots are +0 there too).
        {
            let m = 6usize;
            let mk = m * TOPK;
            let sel = selections(m, "partial");
            let (mut g, mut u) = rows_ptrs(&f, &sel);
            // 9 both-null slots (all compare equal: more than the 8-token tile) + gate-only + up-only.
            let nulls: [(usize, &str); 11] = [(10, "g"), (13, "u"), (14, "gu"), (21, "gu"), (25, "gu"), (30, "gu"),
                (33, "gu"), (38, "gu"), (41, "gu"), (47, "gu"), (55, "gu")];
            for &(p, w) in &nulls {
                if w.contains('g') { g[p] = 0; }
                if w.contains('u') { u[p] = 0; }
            }
            let (dg, du) = (upload(&gpu, &g), upload(&gpu, &u));
            let vch: Vec<i32> = (0..mk as i32).flat_map(|p| [p, p / TOPK as i32, p, 1]).collect();
            dch.copy_from_host(&vch).unwrap();
            clear();
            let rc = unsafe {
                rows(dtype as i32, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8, dch.as_ptr(),
                    m as i32, TOPK as i32, dx.as_ptr(), dout.as_mut_ptr(), N_FF as i32, HID as i32)
            };
            assert_eq!(rc, 0);
            let h = read(n_out);
            let dec: Vec<i32> = (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect();
            dch.copy_from_host(&dec).unwrap();
            for r in 0..m {
                let (dgr, dur) = (upload(&gpu, &g[r * TOPK..(r + 1) * TOPK]), upload(&gpu, &u[r * TOPK..(r + 1) * TOPK]));
                clear();
                let rc = unsafe {
                    grouped(dtype as i32, dgr.as_ptr() as *const *const u8, dur.as_ptr() as *const *const u8,
                        dch.as_ptr(), TOPK as i32, dx.as_ptr().add(r * HID), dout.as_mut_ptr(), N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0);
                let hd = read(TOPK * N_FF);
                assert_eq!(f32_bytes(&h[r * TOPK * N_FF..(r + 1) * TOPK * N_FF]), f32_bytes(&hd),
                           "{name} null slots: rows-entry row {r} != decode entry");
            }
            for &(p, _) in &nulls {
                assert!(h[p * N_FF..(p + 1) * N_FF].iter().all(|v| v.to_bits() == 0), "{name}: null slot {p} not +0");
            }
            n_checked += mk * N_FF;
        }
        // Odd block count (768 = 3 blocks), 40 rows (partial work-group), aligned and +2 B misaligned
        // slot pointers (byte-gather path), chunk and rows entries: GV2 == K2.
        {
            const NR: usize = 40;
            const NC: usize = 768;
            let g_len = NR * NC / QK * bb;
            let mut tab = vec![0u8; 4 * g_len + 2];
            let w: Vec<u8> = (0..4).flat_map(|_| gen_iq(&mut rng, dtype, bb, NR, NC)).collect();
            for shift in [0usize, 2] {
                tab[shift..shift + 4 * g_len].copy_from_slice(&w);
                let dt = upload(&gpu, &tab);
                let base = dt.as_ptr() as u64 + shift as u64;
                let gp: Vec<u64> = vec![base, base + 2 * g_len as u64];
                let up: Vec<u64> = vec![base + g_len as u64, base + 3 * g_len as u64];
                let (dg, du) = (upload(&gpu, &gp), upload(&gpu, &up));
                let xs = upload(&gpu, &rng.f32s(2 * NC));
                let ch: Vec<i32> = vec![0, 0, 0, 1, 1, 1, 1, 1];
                dch.copy_from_host(&ch).unwrap();
                let run = |gv2: bool, rows_entry: bool| -> Vec<f32> {
                    if !gv2 { set_env("LAIATH_GU2", Some("0")); }
                    clear();
                    let rc = unsafe {
                        if rows_entry {
                            rows(dtype as i32, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8,
                                dch.as_ptr(), 2, 1, xs.as_ptr(), dout.as_mut_ptr(), NR as i32, NC as i32)
                        } else {
                            grouped(dtype as i32, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8,
                                dch.as_ptr(), 2, xs.as_ptr(), dout.as_mut_ptr(), NR as i32, NC as i32)
                        }
                    };
                    reset_env();
                    assert_eq!(rc, 0, "{name} shape rc");
                    read(n_out)
                };
                let k2 = run(false, false);
                assert!(k2[..2 * NR].iter().all(|v| v.is_finite()), "{name} shape K2 non-finite");
                assert_eq!(f32_bytes(&run(true, false)), f32_bytes(&k2), "{name} 40x768 shift {shift}: GV2 chunk != K2");
                assert_eq!(f32_bytes(&run(true, true)), f32_bytes(&k2), "{name} 40x768 shift {shift}: GV2 rows != K2");
                n_checked += 4 * NR;
            }
        }
        println!("  {name}: chunk tables x 3 work-group shapes == K2, rows m=1..5,8 x 3 sharing kinds == decode entry, 11 null slots (m=6) +0 == decode, 40x768 aligned/misaligned == K2");
    }
    reset_env();
    println!("GV2-BITEQ checked_outputs={n_checked}");
    println!("*** PASS gv2 bit-equal to K2 and to the decode entry ***");
}

/// Per-call device time, K2 vs GV2, at the qwen4exp shape. Slot table: 1024 VRAM records of the
/// served stride 1511424 B (gate | up | down area), rotated so no call's weights are L2-resident
/// (37 coprime to 1024). AR = 10 chunks {i, 0, i, 1}; verify m = 2 / 3 rows with D distinct experts
/// among the m * 10 slots (the rest repeat row 0's experts). `l2` = the same 10 experts every call
/// (compute-bound bound). GB/s = distinct experts' gate + up bytes / time.
#[laiath_test_macros::laiath_test(
    wl="PERF-SWEEP", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn gv2_gateup_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    if cfg!(windows) {
        println!("GV2-BENCH BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv");
        return;
    }
    let _env = EnvGuard::take();
    const SLOT: usize = 1_511_424;
    const NV: usize = 1024;
    const SETS: usize = 40;
    const ITERS: usize = 160;
    let mut rng = Rng::new(0x6B2);
    let vtab = gpu.alloc::<u8>(NV * SLOT).expect("slot table");
    let dx = upload(&gpu, &rng.f32s(8 * HID));
    let out = gpu.alloc::<f32>(8 * TOPK * N_FF).unwrap();
    // GV2 work-group rows to time ("0" = the shipped default).
    let ks_list: Vec<String> = std::env::var("GV2_BENCH_RGW").unwrap_or_else(|_| "0,8,32".into())
        .split(',').map(|s| s.trim().to_string()).collect();
    for &(dtype, name, bb) in &IQ_FORMATS {
        let iq_bytes = N_FF * HID / QK * bb;
        let tmpl: Vec<Vec<u8>> = (0..16).map(|_| gen_iq(&mut rng, dtype, bb, 2 * N_FF, HID)).collect();
        for s in 0..NV {
            let dst: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, 2 * iq_bytes);
            dst.copy_from_host(&tmpl[s % 16]).unwrap();
        }
        let vb = vtab.as_ptr() as u64;
        // (label, m, distinct) cases; distinct experts are slots c*TOPK*m + i (rotated), repeats copy row 0.
        let cases: [(&str, usize, usize); 7] =
            [("ar", 1, 10), ("l2", 1, 10), ("m2d20", 2, 20), ("m2d15", 2, 15), ("m3d30", 3, 30), ("m3d24", 3, 24), ("m3d15", 3, 15)];
        for &(label, m, distinct) in &cases {
            let mk = m * TOPK;
            let mut sets = Vec::new();
            for c in 0..SETS {
                let cc = if label == "l2" { 0 } else { c };
                let uniq: Vec<u64> = (0..distinct).map(|i| vb + (((cc * 30 + i) * 37 % NV) * SLOT) as u64).collect();
                // slot p: first `distinct` slots take uniq in order, the rest repeat row 0 (p - distinct) % 10
                // at a position not already holding it in that row.
                let mut g = vec![0u64; mk];
                for p in 0..mk {
                    g[p] = if p < distinct { uniq[p] } else { uniq[(p - distinct + 3 * (p / TOPK)) % TOPK] };
                }
                // A row must not hold one expert twice: fall back to unique when it would.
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
                let u: Vec<u64> = g.iter().map(|&p| p + iq_bytes as u64).collect();
                let n_uniq = { let mut s = g.clone(); s.sort(); s.dedup(); s.len() };
                let ch: Vec<i32> = (0..mk as i32).flat_map(|p| [p, p / TOPK as i32, p, 1]).collect();
                sets.push((upload(&gpu, &g), upload(&gpu, &u), upload(&gpu, &ch), n_uniq));
            }
            let n_uniq = sets[0].3;
            let call = |c: usize, use_rows: bool| {
                let s = &sets[c % SETS];
                let rc = unsafe {
                    if use_rows {
                        rows(dtype as i32, s.0.as_ptr() as *const *const u8, s.1.as_ptr() as *const *const u8,
                            s.2.as_ptr(), m as i32, TOPK as i32, dx.as_ptr(), out.as_mut_ptr(), N_FF as i32, HID as i32)
                    } else {
                        grouped(dtype as i32, s.0.as_ptr() as *const *const u8, s.1.as_ptr() as *const *const u8,
                            s.2.as_ptr(), mk as i32, dx.as_ptr(), out.as_mut_ptr(), N_FF as i32, HID as i32)
                    }
                };
                assert_eq!(rc, 0);
            };
            let bytes = (2 * n_uniq * iq_bytes) as f64;
            set_env("LAIATH_GU2", Some("0"));
            let k2 = dev_us(&gpu, ITERS, SETS, &mut |c| call(c, false));
            reset_env();
            let mut line = format!("GV2-BENCH dtype={name} case={label} m={m} distinct={n_uniq} k2_us={k2:.1} k2_GBps={:.1}",
                                   bytes / k2 / 1e3);
            for ks in &ks_list {
                if ks != "0" { set_env("LAIATH_GU2_RGW", Some(ks)); }
                let gv = dev_us(&gpu, ITERS, SETS, &mut |c| call(c, m > 1));
                reset_env();
                line += &format!(" gv2_rgw{ks}_us={gv:.1} gv2_rgw{ks}_GBps={:.1} x{:.2}", bytes / gv / 1e3, k2 / gv);
            }
            println!("{line}");
        }
    }
    reset_env();
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
