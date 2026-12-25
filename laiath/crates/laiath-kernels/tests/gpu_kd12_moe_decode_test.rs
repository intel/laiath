// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-12 MoE decode row-tiled kernels (task 11-10-qwen38-flash-next-iq2xs-s1-perf, design doc
//! KD-12-design.md of LAIATH PR #1795). Both kernels sit
//! behind the existing entries (selected when nrows % 8 == 0, `LAIATH_KD12=0` keeps the old ones;
//! the gate/up row tile is opt-in, `LAIATH_KD12_GU=1`, and the oracle / HEAD tests turn it on):
//! `laiath_esimd_moe_gate_up_swiglu_iq_grouped` (IQ2_S / IQ2_XXS / IQ1_M gate/up + SwiGLU, f32 io)
//! and `laiath_esimd_dequant_matvec_q2_0_scattered_m` (Q2_0 down, f32 io).
//!
//! Oracle: `laiath_model::dequant_ref::dequant_row` f32 weights, f64 dot over the f32 inputs.
//! Gates per output row: cosine >= 0.9999 and rel-L2 <= 1e-4 (fp32 accumulation, exact weights);
//! one-hot columns of the down kernel are bit-exact vs the oracle (element order + the
//! sum(code*x) - sum(x) rewrite); rows outside every chunk keep their sentinel; null slots write
//! +0; partial last work-group (40 rows); nt > 1; run-to-run bit-exact (8 runs).
//! `kd12_decode_bench` times one decode layer's gate/up and down calls on top-10-of-512 routing,
//! rotating the expert set every call (weights not L2-resident), and prints us/call and GB/s.
//! Run it as is (shipped default: KD-12 down + K2 gate/up), with LAIATH_KD12_GU=1 (both KD-12)
//! and with LAIATH_KD12=0 (old kernels) for the A/B.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_kd12_moe_decode_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_grouped;
use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_model::dequant_ref::dequant_row;

const QK_IQ: usize = 256;
const QK_Q2: usize = 64;
const BB_Q2: usize = 18;
// Qwen3.8 flash-next: expert FFN 640, hidden 2560, top-10.
const N_FF: usize = 640;
const HID: usize = 2560;
const TOPK: usize = 10;
const R2R_RUNS: usize = 8;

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
    /// Signed normal fp16 with |d| in 2^-7..2^-3.
    fn f16_bits(&mut self) -> u16 {
        let e = 8 + (self.next() % 5) as u16;
        let m = (self.next() & 0x3FF) as u16;
        let s = ((self.next() & 1) as u16) << 15;
        s | (e << 10) | m
    }
}

fn gen_iq(rng: &mut Rng, dtype: u32, bb: usize, nrows: usize, ncols: usize) -> Vec<u8> {
    let mut w = vec![0u8; nrows * ncols / QK_IQ * bb];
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

fn gen_q2_0(rng: &mut Rng, nrows: usize, ncols: usize) -> Vec<u8> {
    let mut w = vec![0u8; nrows * ncols / QK_Q2 * BB_Q2];
    for blk in w.chunks_mut(BB_Q2) {
        blk[..2].copy_from_slice(&rng.f16_bits().to_le_bytes());
        for b in &mut blk[2..] { *b = rng.next() as u8; }
    }
    w
}

fn dequant_matrix(dtype: u32, w: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    let rb = w.len() / nrows;
    let mut out = vec![0f32; nrows * ncols];
    for r in 0..nrows {
        dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut out[r * ncols..(r + 1) * ncols]).expect("dequant_row");
    }
    out
}

fn dot64(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

/// Per output row: finite, rel-L2 <= rel_tol, cosine >= 0.9999.
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], rows: &[usize], nrows: usize, rel_tol: f64) {
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for &t in rows {
        let g = &gpu[t * nrows..(t + 1) * nrows];
        let r = &refv[t * nrows..(t + 1) * nrows];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..nrows {
            let gi = g[i] as f64;
            assert!(gi.is_finite(), "{tag}: row {t} col {i} non-finite");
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
        assert!(cos >= 0.9999, "{tag}: row {t} cosine {cos:.6} < 0.9999");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() { d.copy_from_host(v).unwrap(); }
    d
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd12_gate_up_decode_vs_cpu_oracle() {
    // The gate/up row tile is opt-in (LAIATH_KD12_GU=1), read by the kernel DLL's C getenv. On
    // Windows std::env::set_var does not reach that getenv (gpu_gdn_batch_n_m_test.rs:40-50), so
    // an in-process set_kd12(true) left the default K2 kernel on, which has no null-slot guard
    // (slots 3 / 7 below) -> GPU page fault, DEVICE_LOST. Run the body in a child process whose
    // environment block carries the opt-in from its start (same on Linux and Windows).
    if std::env::var("KD12_GU_CHILD").is_err() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args(["--exact", "kd12_gate_up_decode_vs_cpu_oracle", "--test-threads=1", "--nocapture"])
            .env("KD12_GU_CHILD", "1")
            .env("LAIATH_KD12", "1")
            .env("LAIATH_KD12_GU", "1")
            .output()
            .expect("spawn the kd12 gate/up child");
        // Prefixed so the child's own libtest summary lines are not read as this binary's.
        for l in String::from_utf8_lossy(&out.stdout).lines().chain(String::from_utf8_lossy(&out.stderr).lines()) {
            println!("  [child] {l}");
        }
        let child_stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "kd12 gate/up child failed: {}", out.status);
        assert!(child_stdout.lines().any(|l| l.contains("test result: ok. 1 passed")),
                "kd12 gate/up child exited 0 but its stdout has no `test result: ok. 1 passed` line (child ran 0 tests?); child stdout summary: {:?}",
                child_stdout.lines().filter(|l| l.contains("test result") || l.contains("running ")).collect::<Vec<_>>());
        return;
    }
    assert_eq!(std::env::var("LAIATH_KD12_GU").as_deref(), Ok("1"), "child env lost the opt-in");
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(1212);
    const SENT: u32 = 0x7F80_00A5; // f32 NaN payload: never produced by the kernel
    // Chunks {slot, x_row, out_row, nt}: 10 decode chunks {i, 0, i, 1} (slot 3 gate-null, slot 7
    // up-null), then {2, 1, 10, 3} (nt = 3 over x rows 1..3). 2 trailing output rows: sentinel.
    const SLOTS: usize = TOPK;
    let mut chunks: Vec<i32> = (0..SLOTS as i32).flat_map(|i| [i, 0, i, 1]).collect();
    chunks.extend_from_slice(&[2, 1, SLOTS as i32, 3]);
    let n_chunks = chunks.len() / 4;
    let covered = SLOTS + 3;
    let orows = covered + 2;
    let xrows = 4;
    for &(dtype, name, bb) in &IQ_FORMATS {
        // 40 rows = 5 row groups: the last work-group of a chunk is partial.
        for &(nrows, ncols) in &[(N_FF, HID), (40, 1024), (24, 512), (8, 256)] {
            let mut wg_f = Vec::new();
            let mut wu_f = Vec::new();
            let mut bufs = Vec::new();
            for _ in 0..SLOTS {
                let g = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                let u = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                wg_f.push(dequant_matrix(dtype, &g, nrows, ncols));
                wu_f.push(dequant_matrix(dtype, &u, nrows, ncols));
                bufs.push((upload(&gpu, &g), upload(&gpu, &u)));
            }
            let mut gp: Vec<u64> = bufs.iter().map(|(g, _)| g.as_ptr() as u64).collect();
            let mut up: Vec<u64> = bufs.iter().map(|(_, u)| u.as_ptr() as u64).collect();
            gp[3] = 0;
            up[7] = 0;
            let (dgp, dup, dc) = (upload(&gpu, &gp), upload(&gpu, &up), upload(&gpu, &chunks));
            let x = rng.f32s(xrows * ncols);
            let dx = upload(&gpu, &x);
            let mut refv = vec![0f64; orows * nrows];
            let mut live = Vec::new();
            for c in 0..n_chunks {
                let (s, x0, o0, nt) = (chunks[4 * c] as usize, chunks[4 * c + 1] as usize,
                                       chunks[4 * c + 2] as usize, chunks[4 * c + 3] as usize);
                for t in 0..nt {
                    if gp[s] == 0 || up[s] == 0 { continue; }
                    live.push(o0 + t);
                    let xt = &x[(x0 + t) * ncols..(x0 + t + 1) * ncols];
                    for n in 0..nrows {
                        let g = dot64(&wg_f[s][n * ncols..(n + 1) * ncols], xt);
                        let u = dot64(&wu_f[s][n * ncols..(n + 1) * ncols], xt);
                        refv[(o0 + t) * nrows + n] = g / (1.0 + (-g).exp()) * u;
                    }
                }
            }
            let dy = upload(&gpu, &vec![f32::from_bits(SENT); orows * nrows]);
            let launch = || -> Vec<f32> {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(
                        dtype as i32, dgp.as_ptr() as *const *const u8, dup.as_ptr() as *const *const u8,
                        dc.as_ptr(), n_chunks as i32, dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
                };
                assert_eq!(rc, 0, "{name} grouped rc");
                let mut h = vec![0f32; orows * nrows];
                dy.copy_to_host(&mut h).unwrap();
                h
            };
            let h = launch();
            for (i, v) in h.iter().enumerate().skip(covered * nrows) {
                assert_eq!(v.to_bits(), SENT, "{name} {nrows}x{ncols}: element {i} past the last chunk row was written");
            }
            for &s in &[3usize, 7] {
                assert!(h[s * nrows..(s + 1) * nrows].iter().all(|v| v.to_bits() == 0), "{name}: null slot {s} not +0");
            }
            check_rows(&format!("{name} kd12 gate/up {nrows}x{ncols}"), &h, &refv, &live, nrows, 1e-4);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&launch()));
        }
    }
    println!("*** PASS kd12 gate/up decode ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd12_down_decode_vs_cpu_oracle() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(1242);
    const SENT: u32 = 0x7F80_00A5;
    let n_batch = TOPK;
    for &(nrows, ncols) in &[(HID, N_FF), (40, 192), (24, 128), (8, 64)] {
        for &m in &[1usize, 2] {
            let slots = m * n_batch;
            let null_slot = 4;
            let ws: Vec<Vec<u8>> = (0..slots).map(|_| gen_q2_0(&mut rng, nrows, ncols)).collect();
            let wf: Vec<Vec<f32>> = ws.iter().map(|w| dequant_matrix(42, w, nrows, ncols)).collect();
            let dws: Vec<_> = ws.iter().map(|w| upload(&gpu, w)).collect();
            let mut ptrs: Vec<u64> = dws.iter().map(|d| d.as_ptr() as u64).collect();
            ptrs[null_slot] = 0;
            let dp = upload(&gpu, &ptrs);
            let mut x = rng.f32s(slots * ncols);
            for v in &mut x[null_slot * ncols..(null_slot + 1) * ncols] { *v = f32::NAN; } // never read
            let dx = upload(&gpu, &x);
            let orows = slots + 2;
            let mut refv = vec![0f64; orows * nrows];
            let live: Vec<usize> = (0..slots).filter(|&s| s != null_slot).collect();
            for &s in &live {
                for n in 0..nrows {
                    refv[s * nrows + n] = dot64(&wf[s][n * ncols..(n + 1) * ncols], &x[s * ncols..(s + 1) * ncols]);
                }
            }
            let dy = upload(&gpu, &vec![f32::from_bits(SENT); orows * nrows]);
            let launch = || -> Vec<f32> {
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q2_0_scattered_m(dp.as_ptr() as *const *const u8, dx.as_ptr(),
                        dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32, m as i32)
                };
                assert_eq!(rc, 0, "scattered_m rc");
                let mut h = vec![0f32; orows * nrows];
                dy.copy_to_host(&mut h).unwrap();
                h
            };
            let h = launch();
            for (i, v) in h.iter().enumerate().skip(slots * nrows) {
                assert_eq!(v.to_bits(), SENT, "down {nrows}x{ncols}: element {i} past the last slot was written");
            }
            assert!(h[null_slot * nrows..(null_slot + 1) * nrows].iter().all(|v| v.to_bits() == 0), "down: null slot not +0");
            check_rows(&format!("q2_0 kd12 down {nrows}x{ncols} m={m}"), &h, &refv, &live, nrows, 1e-4);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&launch()));

            // Element order: one-hot input rows e_k give column k of the oracle bit-exactly.
            if nrows == HID && m == 1 {
                for &k in &[0usize, 1, 4, 15, 16, 31, 63, 64, 100, ncols - 1] {
                    let mut e = vec![0f32; slots * ncols];
                    for s in 0..slots { e[s * ncols + k] = 1.0; }
                    dx.copy_from_host(&e).unwrap();
                    let h1 = launch();
                    for &s in &live {
                        for n in 0..nrows {
                            let (gv, ov) = (h1[s * nrows + n], wf[s][n * ncols + k]);
                            assert!(gv == ov, "down one-hot k={k} slot {s} row {n}: {:#x} vs {:#x}", gv.to_bits(), ov.to_bits());
                        }
                    }
                }
                println!("  q2_0 kd12 down: one-hot columns bit-exact vs oracle");
            }
        }
    }
    println!("*** PASS kd12 down decode ***");
}

/// Normal / zero fp16 bits -> f32 (the generators only emit normal scales).
fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    if e == 0 { return s * m * (2f32).powi(-24); }
    s * (1.0 + m / 1024.0) * (2f32).powi(e - 15)
}

#[allow(unused_unsafe)]
fn set_kd12(on: bool) {
    // SAFETY: single-threaded test (--test-threads=1); the kernels read LAIATH_KD12 and
    // LAIATH_KD12_GU (gate/up row-tile opt-in, default off) per call.
    unsafe {
        std::env::set_var("LAIATH_KD12", if on { "1" } else { "0" });
        std::env::set_var("LAIATH_KD12_GU", if on { "1" } else { "0" });
    }
}

const U32: f64 = 1.0 / (1u64 << 24) as f64; // fp32 unit roundoff
/// Stated old-vs-new bounds (design doc KD-12 field 9): both kernels sum the same fp32 products in
/// a different order, so per output |new - old| <= (D_old + D_new) * u * S, S = sum |term|, D =
/// the longest chain of fp32 ops a term passes through. Gate/up: D_old (K2: 256-wide tree sum 8 +
/// 3 blocks per thread + ksplit 4 + product 1) + D_new (16 lane FMAs + fold 4 + ks 10) ~ 46, stated
/// 256; down: D_old (16-lane FMA chain over 40 groups + reduce 15) + D_new (4 + d-scale 1 + 10 +
/// fold 4 + the sum(x) chain 6 + 10 + 1) ~ 91, stated 128.
const GU_D: f64 = 256.0;
const DN_D: f64 = 128.0;
/// esimd::exp (new) vs sycl::exp (old K2) in the SiLU: relative slack on |h|.
const EXP_SLACK: f64 = 128.0;

/// Plan §18.17 per-KD ULT: KD-12 vs the HEAD kernels (`LAIATH_KD12=0` in the same process) on a
/// C-A2 slot table (record = gate | up | down) for gate dtypes {16, 22, 29} x down 42, k = 10
/// slots including the highest slot index (its down plane ends the allocation), with the table in
/// VRAM and in host USM (malloc_host). Per element |new - old| <= the stated reduction-order bound;
/// VRAM and host-USM outputs of each kernel are bit-identical; KD-12 R2R bit-exact (8 runs).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd12_vs_head_kernels_vram_and_host_slots() {
    use laiath_kernels::gpu::HostBuffer;
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N_SLOTS: usize = 16;
    let used: [usize; TOPK] = [15, 0, 3, 7, 9, 11, 12, 13, 14, 2];
    let mut rng = Rng::new(1817);
    let x = rng.f32s(HID);
    let gu_in = rng.f32s(TOPK * N_FF);
    let dx = upload(&gpu, &x);
    let dgu_in = upload(&gpu, &gu_in);
    let chunks: Vec<i32> = (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect();
    let dc = upload(&gpu, &chunks);
    let gu_out = gpu.alloc::<f32>(TOPK * N_FF).unwrap();
    let dn_out = gpu.alloc::<f32>(TOPK * HID).unwrap();
    let (mut worst_gu, mut worst_dn) = (0f64, 0f64);
    for &(dtype, name, bb) in &IQ_FORMATS {
        let g_len = N_FF * HID / QK_IQ * bb;
        let d_len = HID * N_FF / QK_Q2 * BB_Q2;
        let rec = 2 * g_len + d_len;
        let mut table = vec![0u8; N_SLOTS * rec];
        for s in 0..N_SLOTS {
            let r = &mut table[s * rec..(s + 1) * rec];
            r[..g_len].copy_from_slice(&gen_iq(&mut rng, dtype, bb, N_FF, HID));
            r[g_len..2 * g_len].copy_from_slice(&gen_iq(&mut rng, dtype, bb, N_FF, HID));
            r[2 * g_len..].copy_from_slice(&gen_q2_0(&mut rng, HID, N_FF));
        }
        // Host oracle terms for the bounds: g, u (f64) and S = sum |w x| per output.
        let (mut g64, mut u64v, mut sg, mut su) = (vec![0f64; TOPK * N_FF], vec![0f64; TOPK * N_FF],
                                                    vec![0f64; TOPK * N_FF], vec![0f64; TOPK * N_FF]);
        let mut sd = vec![0f64; TOPK * HID];
        for (i, &s) in used.iter().enumerate() {
            let r = &table[s * rec..(s + 1) * rec];
            let wg = dequant_matrix(dtype, &r[..g_len], N_FF, HID);
            let wu = dequant_matrix(dtype, &r[g_len..2 * g_len], N_FF, HID);
            for n in 0..N_FF {
                let (a, b) = (&wg[n * HID..(n + 1) * HID], &wu[n * HID..(n + 1) * HID]);
                g64[i * N_FF + n] = dot64(a, &x);
                u64v[i * N_FF + n] = dot64(b, &x);
                sg[i * N_FF + n] = a.iter().zip(&x).map(|(&w, &v)| (w as f64 * v as f64).abs()).sum();
                su[i * N_FF + n] = b.iter().zip(&x).map(|(&w, &v)| (w as f64 * v as f64).abs()).sum();
            }
            // Down terms of the KD-12 rewrite: |d| (code |x| + |x|) >= |w x|, so S uses (|w| + |d|) |x|.
            let dr = &r[2 * g_len..];
            let wd = dequant_matrix(42, dr, HID, N_FF);
            let xin = &gu_in[i * N_FF..(i + 1) * N_FF];
            let nb = N_FF / QK_Q2;
            for n in 0..HID {
                let mut acc = 0f64;
                for b in 0..nb {
                    let o = (n * nb + b) * BB_Q2;
                    let d = f16_to_f32(u16::from_le_bytes([dr[o], dr[o + 1]])).abs() as f64;
                    for j in 0..QK_Q2 {
                        let c = b * QK_Q2 + j;
                        acc += (wd[n * N_FF + c].abs() as f64 + d) * (xin[c] as f64).abs();
                    }
                }
                sd[i * HID + n] = acc;
            }
        }
        let dev_table = upload(&gpu, &table);
        let host_table = HostBuffer::new(table.len()).expect("malloc_host");
        unsafe { host_table.write(0, &table); }
        let mut outs: Vec<(&str, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
        for (mem, base) in [("vram", dev_table.as_ptr() as u64), ("host", host_table.as_ptr() as u64)] {
            let gp: Vec<u64> = used.iter().map(|&s| base + (s * rec) as u64).collect();
            let up: Vec<u64> = gp.iter().map(|&p| p + g_len as u64).collect();
            let dp: Vec<u64> = gp.iter().map(|&p| p + 2 * g_len as u64).collect();
            assert_eq!(dp[0] + d_len as u64, base + table.len() as u64, "slot 15's down plane must end the table");
            let (dgp, dup, ddp) = (upload(&gpu, &gp), upload(&gpu, &up), upload(&gpu, &dp));
            let run_gu = || -> Vec<f32> {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, dgp.as_ptr() as *const *const u8,
                        dup.as_ptr() as *const *const u8, dc.as_ptr(), TOPK as i32, dx.as_ptr(), gu_out.as_mut_ptr(),
                        N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0, "{name} {mem} gate/up rc");
                let mut h = vec![0f32; TOPK * N_FF];
                gu_out.copy_to_host(&mut h).unwrap();
                h
            };
            let run_dn = || -> Vec<f32> {
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q2_0_scattered_m(ddp.as_ptr() as *const *const u8, dgu_in.as_ptr(),
                        dn_out.as_mut_ptr(), HID as i32, N_FF as i32, TOPK as i32, 1)
                };
                assert_eq!(rc, 0, "{name} {mem} down rc");
                let mut h = vec![0f32; TOPK * HID];
                dn_out.copy_to_host(&mut h).unwrap();
                h
            };
            set_kd12(false);
            let (h_old, d_old) = (run_gu(), run_dn());
            set_kd12(true);
            let (h_new, d_new) = (run_gu(), run_dn());
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run_gu()));
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run_dn()));
            // Gate/up: |dh| <= 1.1 dg (|u| + du) + |silu(g)| du + EXP_SLACK u |h|.
            let (mut wr, mut ex) = (0f64, 0usize);
            for i in 0..TOPK * N_FF {
                let (g, u) = (g64[i], u64v[i]);
                let (dg, du) = (GU_D * U32 * sg[i], GU_D * U32 * su[i]);
                let silu = g / (1.0 + (-g).exp());
                let bound = 1.1 * dg * (u.abs() + du) + silu.abs() * du + EXP_SLACK * U32 * (silu * u).abs();
                let diff = (h_new[i] as f64 - h_old[i] as f64).abs();
                assert!(h_new[i].is_finite() && diff <= bound,
                        "{name} {mem} gate/up elem {i}: new {} old {} |diff| {diff:.3e} > bound {bound:.3e}", h_new[i], h_old[i]);
                if h_new[i] == h_old[i] { ex += 1; }
                wr = wr.max(diff / bound.max(1e-300));
            }
            println!("  {name} {mem} gate/up vs HEAD: max |diff|/bound {wr:.4}, bit-equal {ex}/{}", TOPK * N_FF);
            worst_gu = worst_gu.max(wr);
            let ex_gu = ex;
            let (mut wr, mut ex, mut wu) = (0f64, 0usize, 0f64);
            for i in 0..TOPK * HID {
                let bound = DN_D * U32 * sd[i];
                let diff = (d_new[i] as f64 - d_old[i] as f64).abs();
                assert!(d_new[i].is_finite() && diff <= bound,
                        "{name} {mem} down elem {i}: new {} old {} |diff| {diff:.3e} > bound {bound:.3e}", d_new[i], d_old[i]);
                if d_new[i] == d_old[i] { ex += 1; }
                wr = wr.max(diff / bound.max(1e-300));
                wu = wu.max(diff / (U32 * sd[i]).max(1e-300));
            }
            println!("  {name} {mem} down vs HEAD: max |diff|/bound {wr:.4} (= {wu:.2} u*S), bit-equal {ex}/{}", TOPK * HID);
            worst_dn = worst_dn.max(wr);
            // Vacuity guard: if every output is bit-identical the LAIATH_KD12 toggle did not reach the kernel.
            if ex_gu == TOPK * N_FF && ex == TOPK * HID {
                if cfg!(windows) {
                    println!("KD12-VS-HEAD BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv");
                    // SAFETY: single-threaded test; back to the shipped defaults.
                    unsafe {
                        std::env::remove_var("LAIATH_KD12");
                        std::env::remove_var("LAIATH_KD12_GU");
                    }
                    return;
                }
                panic!("{name} {mem}: KD-12 and HEAD outputs bit-identical, the LAIATH_KD12 toggle had no effect");
            }
            outs.push((mem, h_old, h_new, d_old, d_new));
        }
        // Same kernel, same bytes, VRAM vs host USM: bit-identical.
        let (a, b) = (&outs[0], &outs[1]);
        assert_eq!(f32_bytes(&a.1), f32_bytes(&b.1), "{name}: HEAD gate/up vram vs host differ");
        assert_eq!(f32_bytes(&a.2), f32_bytes(&b.2), "{name}: KD-12 gate/up vram vs host differ");
        assert_eq!(f32_bytes(&a.3), f32_bytes(&b.3), "{name}: HEAD down vram vs host differ");
        assert_eq!(f32_bytes(&a.4), f32_bytes(&b.4), "{name}: KD-12 down vram vs host differ");
        println!("  {name}: vram == host bit-exact for HEAD and KD-12 (gate/up and down)");
    }
    // SAFETY: single-threaded test; back to the shipped defaults.
    unsafe {
        std::env::remove_var("LAIATH_KD12");
        std::env::remove_var("LAIATH_KD12_GU");
    }
    println!("KD12-VS-HEAD worst |diff|/bound gate/up {worst_gu:.4} down {worst_dn:.4}");
    println!("*** PASS kd12 vs HEAD kernels ***");
}

/// Random bytes with every block scale forced to a finite normal fp16 (bench data, no oracle).
fn gen_fast(rng: &mut Rng, n: usize, bb: usize, iq1m: bool) -> Vec<u8> {
    let mut w = vec![0u8; n];
    for c in w.chunks_mut(8) {
        let v = rng.next().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    for blk in w.chunks_mut(bb) {
        if iq1m {
            blk[55] = (blk[55] & 0x8F) | 0x20;
        } else {
            blk[1] = (blk[1] & 0x83) | 0x20;
        }
    }
    w
}

/// One decode layer = gate/up grouped over 10 chunks {i, 0, i, 1} + down scattered_m (n_batch 10,
/// m 1), with the 10 experts taken from a rotating window of the 512 (call c uses experts
/// 10c .. 10c+9 mod 512), so each call streams its weights from memory. Prints us/call and the
/// achieved weight GB/s (bytes = the 10 experts' gate + up / down matrices). Asserts rc only.
/// The tier taken is the one-shot `KERNEL-TIER` stderr line (LAIATH_KD12=0 = old kernels).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd12_decode_bench() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N_EXP: usize = 512;
    const SETS: usize = 51; // 51 x 10 distinct experts per pass
    const ITERS: usize = 4 * SETS;
    let off = |k: &str| std::env::var(k).map(|v| v.trim() == "0").unwrap_or(false);
    let gu_on = std::env::var("LAIATH_KD12_GU").map(|v| v.trim() != "0" && !v.trim().is_empty()).unwrap_or(false);
    let tier = if off("LAIATH_KD12") { "old" } else if gu_on { "kd12+gu" } else { "kd12" };
    let mut rng = Rng::new(4096);
    let q2_bytes = HID * N_FF / QK_Q2 * BB_Q2;
    let down: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, q2_bytes, BB_Q2, false))).collect();
    let set_ptrs = |base: &[DeviceBuffer<u8>], c: usize| -> Vec<u64> {
        (0..TOPK).map(|i| base[(c * TOPK + i) % N_EXP].as_ptr() as u64).collect()
    };
    let dsets: Vec<DeviceBuffer<u64>> = (0..SETS).map(|c| upload(&gpu, &set_ptrs(&down, c))).collect();
    let chunks: Vec<i32> = (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect();
    let dc = upload(&gpu, &chunks);
    let dx = upload(&gpu, &rng.f32s(HID));
    let gu = upload(&gpu, &rng.f32s(TOPK * N_FF));
    let out = gpu.alloc::<f32>(TOPK * HID).unwrap();
    let time_us = |f: &mut dyn FnMut(usize)| -> f64 {
        for c in 0..SETS { f(c); }
        gpu.sync();
        let t = std::time::Instant::now();
        for i in 0..ITERS { f(i % SETS); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / ITERS as f64
    };
    let t_dn = time_us(&mut |c| {
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q2_0_scattered_m(dsets[c].as_ptr() as *const *const u8, gu.as_ptr(),
                out.as_mut_ptr(), HID as i32, N_FF as i32, TOPK as i32, 1)
        };
        assert_eq!(rc, 0);
    });
    let dn_bytes = (TOPK * q2_bytes) as f64;
    println!("BENCH {tier} q2_0 down {HID}x{N_FF} x{TOPK}: {t_dn:.1} us/call, {:.1} GB/s", dn_bytes / t_dn / 1e3);
    for &(dtype, name, bb) in &IQ_FORMATS {
        let iq_bytes = N_FF * HID / QK_IQ * bb;
        let gate: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, iq_bytes, bb, dtype == 29))).collect();
        let up: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, iq_bytes, bb, dtype == 29))).collect();
        let gsets: Vec<DeviceBuffer<u64>> = (0..SETS).map(|c| upload(&gpu, &set_ptrs(&gate, c))).collect();
        let usets: Vec<DeviceBuffer<u64>> = (0..SETS).map(|c| upload(&gpu, &set_ptrs(&up, c))).collect();
        let gu_call = |c: usize| {
            let rc = unsafe {
                laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, gsets[c].as_ptr() as *const *const u8,
                    usets[c].as_ptr() as *const *const u8, dc.as_ptr(), TOPK as i32, dx.as_ptr(), gu.as_mut_ptr(),
                    N_FF as i32, HID as i32)
            };
            assert_eq!(rc, 0);
        };
        let t_gu = time_us(&mut |c| gu_call(c));
        let gu_bytes = (2 * TOPK * iq_bytes) as f64;
        let t_layer = time_us(&mut |c| {
            gu_call(c);
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q2_0_scattered_m(dsets[c].as_ptr() as *const *const u8, gu.as_ptr(),
                    out.as_mut_ptr(), HID as i32, N_FF as i32, TOPK as i32, 1)
            };
            assert_eq!(rc, 0);
        });
        println!("BENCH {tier} {name} gate/up {N_FF}x{HID} x{TOPK}: {t_gu:.1} us/call, {:.1} GB/s | layer gate/up+down {t_layer:.1} us, {:.1} GB/s, x48 = {:.3} ms/token",
                 gu_bytes / t_gu / 1e3, (gu_bytes + dn_bytes) / t_layer / 1e3, t_layer * 48.0 / 1e3);
        let mut h = vec![0f32; TOPK * HID];
        out.copy_to_host(&mut h).unwrap();
        assert!(h.iter().all(|v| v.is_finite()), "{name}: non-finite layer output");

        // Host-USM slots (the host tier's zero-copy reads): C-A2 records in malloc_host, 6 sets.
        const SETS_H: usize = 6;
        let rec = 2 * iq_bytes + q2_bytes;
        let host = laiath_kernels::gpu::HostBuffer::new(SETS_H * TOPK * rec).expect("malloc_host");
        for s in 0..SETS_H * TOPK {
            let mut r = gen_fast(&mut rng, 2 * iq_bytes, bb, dtype == 29);
            r.extend_from_slice(&gen_fast(&mut rng, q2_bytes, BB_Q2, false));
            unsafe { host.write(s * rec, &r); }
        }
        let hp = |c: usize, off: usize| -> Vec<u64> {
            (0..TOPK).map(|i| host.as_ptr() as u64 + ((c * TOPK + i) * rec + off) as u64).collect()
        };
        let hg: Vec<_> = (0..SETS_H).map(|c| upload(&gpu, &hp(c, 0))).collect();
        let hu: Vec<_> = (0..SETS_H).map(|c| upload(&gpu, &hp(c, iq_bytes))).collect();
        let hd: Vec<_> = (0..SETS_H).map(|c| upload(&gpu, &hp(c, 2 * iq_bytes))).collect();
        let mut t_host = 0.0;
        let reps = 3 * SETS_H;
        for pass in 0..2 {
            gpu.sync();
            let t = std::time::Instant::now();
            for i in 0..reps {
                let c = i % SETS_H;
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, hg[c].as_ptr() as *const *const u8,
                        hu[c].as_ptr() as *const *const u8, dc.as_ptr(), TOPK as i32, dx.as_ptr(), gu.as_mut_ptr(),
                        N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0);
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q2_0_scattered_m(hd[c].as_ptr() as *const *const u8, gu.as_ptr(),
                        out.as_mut_ptr(), HID as i32, N_FF as i32, TOPK as i32, 1)
                };
                assert_eq!(rc, 0);
            }
            gpu.sync();
            if pass == 1 { t_host = t.elapsed().as_secs_f64() * 1e6 / reps as f64; }
        }
        println!("BENCH {tier} {name} host-USM slots: layer gate/up+down {t_host:.1} us, {:.1} GB/s over PCIe",
                 (gu_bytes + dn_bytes) / t_host / 1e3);
    }
}

/// KD-12b Step 0 (DA-43, plan §18.31.3 decision 3): served-mix accounting of K2 (gate/up) and K1
/// (down) at the qwen4exp decode shape (640 x 2560, k 10). The slot table is one VRAM allocation
/// of C-A2 records (gate | up | down) at the served stride `slot_bytes` 1511424 (srv.log:146),
/// rotated over 1024 slots (not L2-resident), plus a host-USM (malloc_host) table of 64 slots.
/// Per call h of the 10 chunks point at host slots (evenly spaced chunk positions), h in
/// {0, 1, 2, 4, 5, 10}. Timing basis: device span between two main-queue stamp kernels around
/// ITERS back-to-back calls (SYCL event profiling, comparable to unitrace device time), and the
/// host wall clock over the same window. No `depend_on_copies_tiers` call: it is a queue
/// dependency and does not change a kernel's own device time. Asserts rc only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd12b_served_mix_bench() {
    use laiath_kernels::gpu::{prefetch_test, HostBuffer};
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SLOT: usize = 1_511_424;
    const NV: usize = 1024;
    const NH: usize = 64;
    const SETS: usize = 40;
    const ITERS: usize = 160;
    const NUNIQ: usize = 16;
    const HS: [usize; 6] = [0, 1, 2, 4, 5, 10];
    let gu_on = std::env::var("LAIATH_KD12_GU").map(|v| v.trim() != "0" && !v.trim().is_empty()).unwrap_or(false);
    let kd12_off = std::env::var("LAIATH_KD12").map(|v| v.trim() == "0").unwrap_or(false);
    let path_k2 = if kd12_off || !gu_on { "k2_default" } else { "kd12_rowtile" };
    let path_k1 = if kd12_off { "q2_0_4row" } else { "kd12_rowtile" };
    println!("KD12B-PATH k2={path_k2} k1={path_k1}");
    let mut rng = Rng::new(0x12B);
    let q2_bytes = HID * N_FF / QK_Q2 * BB_Q2;
    let chunks: Vec<i32> = (0..TOPK as i32).flat_map(|i| [i, 0, i, 1]).collect();
    let dc = upload(&gpu, &chunks);
    let dx = upload(&gpu, &rng.f32s(HID));
    let gu = upload(&gpu, &rng.f32s(TOPK * N_FF));
    let out = gpu.alloc::<f32>(TOPK * HID).unwrap();
    let vtab = gpu.alloc::<u8>(NV * SLOT).expect("VRAM slot table");
    let htab = HostBuffer::new(NH * SLOT).expect("malloc_host slot table");
    // Device span (us/call) and wall (us/call) of ITERS calls of f(set).
    let measure = |f: &mut dyn FnMut(usize)| -> (f64, f64) {
        for c in 0..SETS { f(c); }
        gpu.sync();
        let _ = prefetch_test::times(1, 16);
        let t = std::time::Instant::now();
        assert_eq!(prefetch_test::stamp(), 0, "stamp");
        for i in 0..ITERS { f(i % SETS); }
        assert_eq!(prefetch_test::stamp(), 0, "stamp");
        gpu.sync();
        let wall = t.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let st = prefetch_test::times(1, 16).expect("stamp times");
        assert_eq!(st.len(), 2, "two stamps");
        let dev = (st[1].0.saturating_sub(st[0].1)) as f64 / 1e3 / ITERS as f64;
        (dev, wall)
    };
    // (dtype name, h) -> (k2 dev, k1 dev, layer dev)
    let mut res: Vec<(&str, usize, f64, f64, f64)> = Vec::new();
    for &(dtype, name, bb) in &IQ_FORMATS {
        let iq_bytes = N_FF * HID / QK_IQ * bb;
        let rec = 2 * iq_bytes + q2_bytes;
        assert!(rec <= SLOT, "{name}: record {rec} > slot {SLOT}");
        let tmpl: Vec<Vec<u8>> = (0..NUNIQ).map(|_| {
            let mut r = gen_fast(&mut rng, 2 * iq_bytes, bb, dtype == 29);
            r.extend_from_slice(&gen_fast(&mut rng, q2_bytes, BB_Q2, false));
            r
        }).collect();
        for s in 0..NV {
            let dst: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, rec);
            dst.copy_from_host(&tmpl[s % NUNIQ]).unwrap();
        }
        for s in 0..NH { unsafe { htab.write(s * SLOT, &tmpl[(s + 7) % NUNIQ]); } }
        let (vb, hb) = (vtab.as_ptr() as u64, htab.as_ptr() as u64);
        for &h in &HS {
            let host_pos: Vec<usize> = (0..h).map(|i| i * TOPK / h).collect();
            let mut sets = Vec::new();
            for c in 0..SETS {
                let mut base = Vec::with_capacity(TOPK);
                let mut nh = 0;
                for j in 0..TOPK {
                    if host_pos.contains(&j) {
                        base.push(hb + (((c * TOPK + nh) % NH) * SLOT) as u64);
                        nh += 1;
                    } else {
                        // 37 is coprime to 1024: 400 distinct VRAM slots per pass.
                        base.push(vb + (((c * TOPK + j) * 37 % NV) * SLOT) as u64);
                    }
                }
                let g: Vec<u64> = base.clone();
                let u: Vec<u64> = base.iter().map(|&p| p + iq_bytes as u64).collect();
                let d: Vec<u64> = base.iter().map(|&p| p + 2 * iq_bytes as u64).collect();
                sets.push((upload(&gpu, &g), upload(&gpu, &u), upload(&gpu, &d)));
            }
            let k2 = |c: usize| {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, sets[c].0.as_ptr() as *const *const u8,
                        sets[c].1.as_ptr() as *const *const u8, dc.as_ptr(), TOPK as i32, dx.as_ptr(), gu.as_mut_ptr(),
                        N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0, "k2 rc");
            };
            let k1 = |c: usize| {
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q2_0_scattered_m(sets[c].2.as_ptr() as *const *const u8, gu.as_ptr(),
                        out.as_mut_ptr(), HID as i32, N_FF as i32, TOPK as i32, 1)
                };
                assert_eq!(rc, 0, "k1 rc");
            };
            let (k2d, k2w) = measure(&mut |c| k2(c));
            let (k1d, k1w) = measure(&mut |c| k1(c));
            let (ld, lw) = measure(&mut |c| { k2(c); k1(c); });
            let hgb = |bytes: usize, us: f64| if h == 0 { 0.0 } else { (h * bytes) as f64 / us / 1e3 };
            println!("KD12B-MIX kernel=k2 dtype={name} us_call={k2d:.1} wall_us={k2w:.1} host_slots={h} vram_slots={} host_GBps_if_bound={:.1}",
                     TOPK - h, hgb(2 * iq_bytes, k2d));
            println!("KD12B-MIX kernel=k1 dtype={name} us_call={k1d:.1} wall_us={k1w:.1} host_slots={h} vram_slots={} host_GBps_if_bound={:.1}",
                     TOPK - h, hgb(q2_bytes, k1d));
            println!("KD12B-MIX kernel=layer dtype={name} us_call={ld:.1} wall_us={lw:.1} host_slots={h} vram_slots={}", TOPK - h);
            res.push((name, h, k2d, k1d, ld));
        }
        let get = |h: usize| res.iter().find(|r| r.0 == name && r.1 == h).copied().unwrap();
        let v = get(0);
        let w: Vec<String> = HS[1..].iter().map(|&h| { let r = get(h); format!("h{h}:k2={:.1},k1={:.1}", r.2, r.3) }).collect();
        println!("KD12B-CLASS dtype={name} all_vram k2={:.1} k1={:.1} | with_host {}", v.2, v.3, w.join(" "));
    }
    let gv = |name: &str, h: usize, k: usize| -> f64 {
        let r = res.iter().find(|r| r.0 == name && r.1 == h).unwrap();
        if k == 2 { r.2 } else { r.3 }
    };
    // Served gate/up dtype mix: IQ2_S 34 layers, IQ2_XXS 11, IQ1_M 3 (plan §18.31.3 decision 2).
    let mix = [("IQ2_S", 34.0), ("IQ2_XXS", 11.0), ("IQ1_M", 3.0)];
    for k in [2usize, 1] {
        let m0: f64 = mix.iter().map(|&(n, l)| l * gv(n, 0, k)).sum::<f64>() / 48.0;
        let m1: f64 = mix.iter().map(|&(n, l)| l * gv(n, 1, k)).sum::<f64>() / 48.0;
        let m5: f64 = mix.iter().map(|&(n, l)| l * gv(n, 5, k)).sum::<f64>() / 48.0;
        let m10: f64 = mix.iter().map(|&(n, l)| l * gv(n, 10, k)).sum::<f64>() / 48.0;
        // 15.05 host reads/step: spread = 15 layers at h=1; clustered = 1 layer h=10 + 1 layer h=5.
        let spread = (33.0 * m0 + 15.0 * m1) / 48.0;
        let clustered = (46.0 * m0 + m5 + m10) / 48.0;
        println!("KD12B-RECON kernel=k{k} mix_all_vram_us={m0:.1} mix_h1_us={m1:.1} spread_15xh1_us_call={spread:.1} clustered_h10+h5_us_call={clustered:.1} served_us_call={}",
                 if k == 2 { "89.2" } else { "28.9" });
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
