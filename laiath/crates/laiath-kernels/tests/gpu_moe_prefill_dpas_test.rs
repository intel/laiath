// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-6 MoE prefill DPAS grouped GEMMs (task 11-10-qwen38-flash-next-iq2xs-s1-perf, design doc
//! KD-6-design.md of LAIATH PR #1795):
//! `laiath_esimd_moe_gate_up_swiglu_iq_dpas` (IQ2_S / IQ2_XXS / IQ1_M gate/up + SwiGLU, bf16 io)
//! and `laiath_esimd_moe_down_q2_0_dpas` (Q2_0 down, bf16 in, f32 scattered out).
//!
//! Oracle: `laiath_model::dequant_ref::dequant_row` f32 weights, f64 dot over the bf16 inputs the
//! kernel actually reads. Gates per output row: cosine >= 0.9999 and rel-L2 <= 8e-3 (gate/up: bf16
//! weights + bf16 output) / <= 1e-4 (down: exact weights, f32 output); one-hot columns of the down
//! kernel are bit-exact vs the oracle (element order); rows outside every tile keep their sentinel;
//! null slots write +0; run-to-run bit-exact (8 runs, output never re-zeroed); arg guards -4.
//! `kd6_prefill_bench` times the per-pair path it replaces against the DPAS path on realistic
//! top-10-of-512 routing (prints numbers; asserts only rc and old-vs-new agreement).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_moe_prefill_dpas_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq2::{
    laiath_esimd_moe_gate_up_swiglu_iq_dpas, laiath_esimd_moe_gate_up_swiglu_iq_grouped,
};
use laiath_kernels::dequant_q2_0::{
    laiath_esimd_dequant_matvec_q2_0_scattered_m, laiath_esimd_moe_down_q2_0_dpas,
};
use laiath_kernels::elementwise::laiath_f32_to_bf16;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_model::dequant_ref::dequant_row;

const QK_IQ: usize = 256;
const QK_Q2: usize = 64;
const BB_Q2: usize = 18;
// Qwen3.8 flash-next: expert FFN 640, hidden 2560.
const N_FF: usize = 640;
const HID: usize = 2560;
const R2R_RUNS: usize = 8;
const TILE: usize = 64;

/// (ggml id, name, block bytes)
const IQ_FORMATS: [(u32, &str, usize); 3] = [(22, "IQ2_S", 82), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)];

// `GpuDevice` drop calls `laiath_gpu_shutdown()` (process-global queue, no refcount): under the default
// parallel test runner the first test to finish tears the queue down under the others (seen as
// AllocFailed / MemcpyFailed in `upload`). Every test takes this lock before `GpuDevice::init`, so the
// device drops before the lock is released (same rule as KD1_GPU_LOCK in gpu_r2r_determinism_test.rs).
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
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

/// Random bytes with every block scale forced to a finite normal fp16 (bench data, no oracle):
/// `iq1m` = d spread over the top nibbles of the u16 scales at [48, 56) (top nibble of byte 55 =
/// sign/exponent bits 12..15), else d = bytes 0..2 (exponent forced to 8).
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

fn dequant_matrix(dtype: u32, w: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    let rb = w.len() / nrows;
    let mut out = vec![0f32; nrows * ncols];
    for r in 0..nrows {
        dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut out[r * ncols..(r + 1) * ncols]).expect("dequant_row");
    }
    out
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
fn dot64(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }
fn u16_bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// Per output row: finite, rel-L2 <= rel_tol, cosine >= 0.9999. Returns (worst rel, worst cos).
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], rows: &[usize], nrows: usize, rel_tol: f64) -> (f64, f64) {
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
    (worst_rel, worst_cos)
}

/// Expert-sorted routing. `counts[s]` pairs for slot s; pair i of the sorted list reads
/// activation row tok_idx[i] (random < m) and its down output goes to out_idx[i] (a random
/// permutation of 0..n_pairs). Tiles split every slot run at `tile` pairs.
struct Routing { tiles: Vec<i32>, tok_idx: Vec<i32>, out_idx: Vec<i32>, slot_of: Vec<usize>, n_pairs: usize }

fn routing_from_counts(rng: &mut Rng, counts: &[usize], m: usize, tile: usize) -> Routing {
    let n_pairs: usize = counts.iter().sum();
    let mut tiles = Vec::new();
    let mut slot_of = Vec::with_capacity(n_pairs);
    let mut off = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        let mut t0 = 0;
        while t0 < c {
            let nt = (c - t0).min(tile);
            tiles.extend_from_slice(&[s as i32, (off + t0) as i32, nt as i32]);
            t0 += nt;
        }
        slot_of.extend(std::iter::repeat_n(s, c));
        off += c;
    }
    let tok_idx: Vec<i32> = (0..n_pairs).map(|_| rng.below(m) as i32).collect();
    let mut out_idx: Vec<i32> = (0..n_pairs as i32).collect();
    for i in (1..n_pairs).rev() { out_idx.swap(i, rng.below(i + 1)); }
    Routing { tiles, tok_idx, out_idx, slot_of, n_pairs }
}

/// Real top-k routing: token t picks k distinct experts of n_exp; pairs p = t * k + j sorted by
/// expert (stable), tok_idx = p / k, out_idx = p.
fn routing_topk(rng: &mut Rng, m: usize, k: usize, n_exp: usize, tile: usize) -> (Routing, Vec<usize>) {
    let mut pair_exp = vec![0usize; m * k];
    for t in 0..m {
        let mut picked: Vec<usize> = Vec::with_capacity(k);
        while picked.len() < k {
            let e = rng.below(n_exp);
            if !picked.contains(&e) { picked.push(e); }
        }
        pair_exp[t * k..(t + 1) * k].copy_from_slice(&picked);
    }
    let mut order: Vec<usize> = (0..m * k).collect();
    order.sort_by_key(|&p| pair_exp[p]);
    let mut tiles = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let e = pair_exp[order[i]];
        let mut j = i;
        while j < order.len() && pair_exp[order[j]] == e && j - i < tile { j += 1; }
        tiles.extend_from_slice(&[e as i32, i as i32, (j - i) as i32]);
        i = j;
    }
    let tok_idx = order.iter().map(|&p| (p / k) as i32).collect();
    let out_idx = order.iter().map(|&p| p as i32).collect();
    let slot_of = order.iter().map(|&p| pair_exp[p]).collect();
    (Routing { tiles, tok_idx, out_idx, slot_of, n_pairs: m * k }, pair_exp)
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
fn kd6_gate_up_dpas_vs_cpu_oracle() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(606);
    const SENT: u16 = 0x7FA5; // bf16 NaN payload: never produced by the kernel
    // nt 1 / 17 / 33 / 70 (70 > 32 = one thread's token super-tile: exercises the t0 loop), one
    // null slot (index 4), tile split at 64 (70 -> 64 + 6).
    let counts = [1usize, 17, 33, 70, 5];
    for &(dtype, name, bb) in &IQ_FORMATS {
        for &(nrows, ncols, m) in &[(N_FF, HID, 40usize), (24, 512, 9), (8, 256, 3)] {
            let slots = counts.len();
            let null_slot = slots - 1;
            let mut wg_f = Vec::new();
            let mut wu_f = Vec::new();
            let mut bufs = Vec::new();
            for _ in 0..slots {
                let g = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                let u = gen_iq(&mut rng, dtype, bb, nrows, ncols);
                // The kernel feeds DPAS bf16 (RNE) weights by design: the oracle does the same.
                let rb = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| bf16_val(bf16_bits(x))).collect() };
                wg_f.push(rb(dequant_matrix(dtype, &g, nrows, ncols)));
                wu_f.push(rb(dequant_matrix(dtype, &u, nrows, ncols)));
                bufs.push((upload(&gpu, &g), upload(&gpu, &u)));
            }
            let mut gp: Vec<u64> = bufs.iter().map(|(g, _)| g.as_ptr() as u64).collect();
            let up: Vec<u64> = bufs.iter().map(|(_, u)| u.as_ptr() as u64).collect();
            gp[null_slot] = 0;
            let dgp = upload(&gpu, &gp);
            let dup = upload(&gpu, &up);
            let r = routing_from_counts(&mut rng, &counts, m, TILE);
            let xb: Vec<u16> = rng.f32s(m * ncols).iter().map(|&v| bf16_bits(v)).collect();
            let xf: Vec<f32> = xb.iter().map(|&b| bf16_val(b)).collect();
            let rows_alloc = r.n_pairs + 2; // 2 trailing sentinel rows
            let mut refv = vec![0f64; rows_alloc * nrows];
            for i in 0..r.n_pairs {
                let s = r.slot_of[i];
                if s == null_slot { continue; }
                let xt = &xf[r.tok_idx[i] as usize * ncols..(r.tok_idx[i] as usize + 1) * ncols];
                for n in 0..nrows {
                    let g = dot64(&wg_f[s][n * ncols..(n + 1) * ncols], xt);
                    let u = dot64(&wu_f[s][n * ncols..(n + 1) * ncols], xt);
                    refv[i * nrows + n] = g / (1.0 + (-g).exp()) * u;
                }
            }
            let dt = upload(&gpu, &r.tiles);
            let dti = upload(&gpu, &r.tok_idx);
            let dx = upload(&gpu, &xb);
            let dy = upload(&gpu, &vec![SENT; rows_alloc * nrows]);
            let n_tiles = (r.tiles.len() / 3) as i32;
            let launch = || -> Vec<u16> {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_dpas(
                        dtype as i32, dgp.as_ptr() as *const *const u8, dup.as_ptr() as *const *const u8,
                        dt.as_ptr(), n_tiles, dti.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
                };
                assert_eq!(rc, 0, "{name} dpas gate/up rc");
                let mut h = vec![0u16; rows_alloc * nrows];
                dy.copy_to_host(&mut h).unwrap();
                h
            };
            let h = launch();
            for (i, &v) in h.iter().enumerate().skip(r.n_pairs * nrows) {
                assert_eq!(v, SENT, "{name}: element {i} past the last pair row was written");
            }
            let mut live = Vec::new();
            for i in 0..r.n_pairs {
                if r.slot_of[i] == null_slot {
                    assert!(h[i * nrows..(i + 1) * nrows].iter().all(|&v| v == 0), "{name}: null-slot pair {i} not +0");
                } else {
                    live.push(i);
                }
            }
            let hf: Vec<f32> = h.iter().map(|&b| bf16_val(b)).collect();
            check_rows(&format!("{name} dpas gate/up {nrows}x{ncols} m={m}"), &hf, &refv, &live, nrows, 8e-3);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || u16_bytes(&launch()));
        }
    }
    // Arg guards: dtype 17, nrows % 8, ncols % 256 -> -4; n_tiles 0 -> 0.
    let d = gpu.alloc::<u64>(64).unwrap();
    let p = d.as_ptr() as *const *const u8;
    let ip = d.as_ptr() as *const i32;
    let xp = d.as_ptr() as *const u16;
    let yp = d.as_mut_ptr() as *mut u16;
    let rc = unsafe {
        [laiath_esimd_moe_gate_up_swiglu_iq_dpas(17, p, p, ip, 1, ip, xp, yp, 8, 256),
         laiath_esimd_moe_gate_up_swiglu_iq_dpas(22, p, p, ip, 1, ip, xp, yp, 12, 256),
         laiath_esimd_moe_gate_up_swiglu_iq_dpas(22, p, p, ip, 1, ip, xp, yp, 8, 96),
         laiath_esimd_moe_gate_up_swiglu_iq_dpas(22, p, p, ip, 0, ip, xp, yp, 8, 256)]
    };
    assert_eq!(rc, [-4, -4, -4, 0], "dpas gate/up arg guard rc");
    println!("*** PASS kd6 dpas gate/up ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd6_down_q2_0_dpas_vs_cpu_oracle() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(642);
    const SENT: u32 = 0x7F80_00A5;
    let counts = [1usize, 17, 33, 70, 5, 64];
    // (HID, N_FF) and (32, 128): 16-row LGRF kernel; (24, 128) and (8, 64): Q2_0DownDpasKernel<4>.
    for &(nrows, ncols) in &[(HID, N_FF), (32, 128), (24, 128), (8, 64)] {
        let slots = counts.len();
        let null_slot = 4;
        let ws: Vec<Vec<u8>> = (0..slots).map(|_| gen_q2_0(&mut rng, nrows, ncols)).collect();
        let wf: Vec<Vec<f32>> = ws.iter().map(|w| dequant_matrix(42, w, nrows, ncols)).collect();
        let dws: Vec<_> = ws.iter().map(|w| upload(&gpu, w)).collect();
        let mut ptrs: Vec<u64> = dws.iter().map(|d| d.as_ptr() as u64).collect();
        ptrs[null_slot] = 0;
        let dp = upload(&gpu, &ptrs);
        let r = routing_from_counts(&mut rng, &counts, 1, TILE);
        let xb: Vec<u16> = rng.f32s(r.n_pairs * ncols).iter().map(|&v| bf16_bits(v)).collect();
        let xf: Vec<f32> = xb.iter().map(|&b| bf16_val(b)).collect();
        let rows_alloc = r.n_pairs + 3;
        let mut refv = vec![0f64; rows_alloc * nrows];
        for i in 0..r.n_pairs {
            let s = r.slot_of[i];
            if s == null_slot { continue; }
            let o = r.out_idx[i] as usize;
            for n in 0..nrows {
                refv[o * nrows + n] = dot64(&wf[s][n * ncols..(n + 1) * ncols], &xf[i * ncols..(i + 1) * ncols]);
            }
        }
        let dt = upload(&gpu, &r.tiles);
        let doi = upload(&gpu, &r.out_idx);
        let dx = upload(&gpu, &xb);
        let dy = upload(&gpu, &vec![f32::from_bits(SENT); rows_alloc * nrows]);
        let n_tiles = (r.tiles.len() / 3) as i32;
        let launch = || -> Vec<f32> {
            let rc = unsafe {
                laiath_esimd_moe_down_q2_0_dpas(dp.as_ptr() as *const *const u8, dt.as_ptr(), n_tiles,
                    dx.as_ptr(), doi.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "down dpas rc");
            let mut h = vec![0f32; rows_alloc * nrows];
            dy.copy_to_host(&mut h).unwrap();
            h
        };
        let h = launch();
        for (i, v) in h.iter().enumerate().skip(r.n_pairs * nrows) {
            assert_eq!(v.to_bits(), SENT, "down: element {i} past the last output row was written");
        }
        let mut live = Vec::new();
        for i in 0..r.n_pairs {
            let o = r.out_idx[i] as usize;
            if r.slot_of[i] == null_slot {
                assert!(h[o * nrows..(o + 1) * nrows].iter().all(|v| v.to_bits() == 0), "down: null-slot pair {i} not +0");
            } else {
                live.push(o);
            }
        }
        check_rows(&format!("q2_0 dpas down {nrows}x{ncols}"), &h, &refv, &live, nrows, 1e-4);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&launch()));

        // Element order: one-hot input rows e_k give column k of the oracle bit-exactly.
        if nrows == HID {
            for &k in &[0usize, 1, 4, 15, 16, 31, 63, 64, 100, ncols - 1] {
                let mut e = vec![0u16; r.n_pairs * ncols];
                for i in 0..r.n_pairs { e[i * ncols + k] = bf16_bits(1.0); }
                dx.copy_from_host(&e).unwrap();
                let h1 = launch();
                for i in 0..r.n_pairs {
                    let s = r.slot_of[i];
                    if s == null_slot { continue; }
                    let o = r.out_idx[i] as usize;
                    for n in 0..nrows {
                        // Exact value equality (the oracle's (0)*(-d) = -0.0 equals the kernel's +0.0).
                        let (gv, ov) = (h1[o * nrows + n], wf[s][n * ncols + k]);
                        assert!(gv == ov, "down one-hot k={k} pair {i} row {n}: {:#x} vs {:#x}", gv.to_bits(), ov.to_bits());
                    }
                }
            }
            println!("  q2_0 dpas down: one-hot columns bit-exact vs oracle");
        }
    }
    let d = gpu.alloc::<u64>(64).unwrap();
    let p = d.as_ptr() as *const *const u8;
    let ip = d.as_ptr() as *const i32;
    let xp = d.as_ptr() as *const u16;
    let yp = d.as_mut_ptr() as *mut f32;
    let rc = unsafe {
        [laiath_esimd_moe_down_q2_0_dpas(p, ip, 1, xp, ip, yp, 12, 64),
         laiath_esimd_moe_down_q2_0_dpas(p, ip, 1, xp, ip, yp, 8, 96),
         laiath_esimd_moe_down_q2_0_dpas(p, ip, 0, xp, ip, yp, 8, 64)]
    };
    assert_eq!(rc, [-4, -4, 0], "down dpas arg guard rc");
    println!("*** PASS kd6 dpas down ***");
}

fn time_ms<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    f();
    gpu.sync();
    let t = std::time::Instant::now();
    for _ in 0..iters { f(); }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

/// Old per-pair path (production prefill today: grouped gate/up with one {p, t, p, 1} chunk per
/// pair + q2_0_scattered_m down) vs KD-6 (f32 -> bf16 convert + DPAS gate/up + DPAS down) on
/// realistic top-10-of-512 routing with real expert shapes. Prints raw ms; asserts rc and that
/// the two paths agree (cosine over the whole down output >= 0.999).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd6_prefill_bench() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N_EXP: usize = 512;
    const K: usize = 10;
    let mut rng = Rng::new(8192);
    let ms_list: Vec<usize> = std::env::var("KD6_BENCH_M")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1024, 8192]);
    // One expert table per format; down shared.
    let q2_bytes = HID * N_FF / QK_Q2 * BB_Q2;
    let down: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, q2_bytes, BB_Q2, false))).collect();
    let down_ptrs: Vec<u64> = down.iter().map(|d| d.as_ptr() as u64).collect();
    // KD6_BENCH_DT = dtype filter (22/16/29); KD6_BENCH_PATH = old | new | both (default).
    let dt_only: Option<u32> = std::env::var("KD6_BENCH_DT").ok().and_then(|v| v.parse().ok());
    let path = std::env::var("KD6_BENCH_PATH").unwrap_or_else(|_| "both".into());
    let (run_old, run_new) = (path != "new", path != "old");
    let span = |v: &[u64], len: usize| -> String {
        format!("[{:#x}, {:#x})", v.iter().min().unwrap(), v.iter().max().unwrap() + len as u64)
    };
    eprintln!("ADDR down experts {} each {q2_bytes} B", span(&down_ptrs, q2_bytes));
    for &(dtype, name, bb) in &IQ_FORMATS {
        if dt_only.is_some_and(|d| d != dtype) { continue; }
        let iq_bytes = N_FF * HID / QK_IQ * bb;
        let gate: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, iq_bytes, bb, dtype == 29))).collect();
        let up: Vec<DeviceBuffer<u8>> = (0..N_EXP).map(|_| upload(&gpu, &gen_fast(&mut rng, iq_bytes, bb, dtype == 29))).collect();
        let gate_ptrs: Vec<u64> = gate.iter().map(|d| d.as_ptr() as u64).collect();
        let up_ptrs: Vec<u64> = up.iter().map(|d| d.as_ptr() as u64).collect();
        let dgp = upload(&gpu, &gate_ptrs);
        let dup = upload(&gpu, &up_ptrs);
        let ddp = upload(&gpu, &down_ptrs);
        for &m in &ms_list {
            let (r, pair_exp) = routing_topk(&mut rng, m, K, N_EXP, TILE);
            let np = r.n_pairs;
            let x = rng.f32s(m * HID);
            let dx = upload(&gpu, &x);
            // Old path inputs: per-pair pointer arrays and chunks {p, t, p, 1}.
            let pg: Vec<u64> = pair_exp.iter().map(|&e| gate_ptrs[e]).collect();
            let pu: Vec<u64> = pair_exp.iter().map(|&e| up_ptrs[e]).collect();
            let pd: Vec<u64> = pair_exp.iter().map(|&e| down_ptrs[e]).collect();
            let chunks: Vec<i32> = (0..np).flat_map(|p| [p as i32, (p / K) as i32, p as i32, 1]).collect();
            let (dpg, dpu, dpd, dch) = (upload(&gpu, &pg), upload(&gpu, &pu), upload(&gpu, &pd), upload(&gpu, &chunks));
            let gu_old = gpu.alloc::<f32>(np * N_FF).unwrap();
            let out_old = gpu.alloc::<f32>(np * HID).unwrap();
            // New path buffers.
            let (dt, dti, doi) = (upload(&gpu, &r.tiles), upload(&gpu, &r.tok_idx), upload(&gpu, &r.out_idx));
            let n_tiles = (r.tiles.len() / 3) as i32;
            let xb = gpu.alloc::<u16>(m * HID).unwrap();
            let gu_new = gpu.alloc::<u16>(np * N_FF).unwrap();
            let out_new = gpu.alloc::<f32>(np * HID).unwrap();
            let rng_of = |p: u64, bytes: usize| format!("[{p:#x}, {:#x})", p + bytes as u64);
            eprintln!("ADDR {name} m={m}: gate {} up {} each {iq_bytes} B", span(&gate_ptrs, iq_bytes), span(&up_ptrs, iq_bytes));
            eprintln!("ADDR {name} m={m}: x {} xb {} gu_new {} out_new {} gu_old {} out_old {} tiles {} tok_idx {} out_idx {} chunks {}",
                rng_of(dx.as_ptr() as u64, m * HID * 4), rng_of(xb.as_ptr() as u64, m * HID * 2),
                rng_of(gu_new.as_ptr() as u64, np * N_FF * 2), rng_of(out_new.as_ptr() as u64, np * HID * 4),
                rng_of(gu_old.as_ptr() as u64, np * N_FF * 4), rng_of(out_old.as_ptr() as u64, np * HID * 4),
                rng_of(dt.as_ptr() as u64, r.tiles.len() * 4), rng_of(dti.as_ptr() as u64, np * 4),
                rng_of(doi.as_ptr() as u64, np * 4), rng_of(dch.as_ptr() as u64, np * 16));

            let old_gu = || {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, dpg.as_ptr() as *const *const u8,
                        dpu.as_ptr() as *const *const u8, dch.as_ptr(), np as i32, dx.as_ptr(), gu_old.as_mut_ptr(),
                        N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0);
            };
            let old_down = || {
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q2_0_scattered_m(dpd.as_ptr() as *const *const u8, gu_old.as_ptr(),
                        out_old.as_mut_ptr(), HID as i32, N_FF as i32, K as i32, m as i32)
                };
                assert_eq!(rc, 0);
            };
            let cvt = || {
                let rc = unsafe { laiath_f32_to_bf16(dx.as_ptr(), xb.as_mut_ptr(), (m * HID) as i32) };
                assert_eq!(rc, 0);
            };
            let new_gu = || {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_dpas(dtype as i32, dgp.as_ptr() as *const *const u8,
                        dup.as_ptr() as *const *const u8, dt.as_ptr(), n_tiles, dti.as_ptr(), xb.as_ptr(),
                        gu_new.as_mut_ptr(), N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0);
            };
            let new_down = || {
                let rc = unsafe {
                    laiath_esimd_moe_down_q2_0_dpas(ddp.as_ptr() as *const *const u8, dt.as_ptr(), n_tiles,
                        gu_new.as_ptr(), doi.as_ptr(), out_new.as_mut_ptr(), HID as i32, N_FF as i32)
                };
                assert_eq!(rc, 0);
            };
            let it_old = if m >= 4096 { 2 } else { 5 };
            let it_new = 10;
            let stage = |s: &str| eprintln!("STAGE {name} m={m} {s}");
            let (mut t_old_gu, mut t_old_dn, mut t_cvt, mut t_new_gu, mut t_new_dn) = (f64::NAN, f64::NAN, 0.0, f64::NAN, f64::NAN);
            if run_old {
                stage("old_gu"); t_old_gu = time_ms(&gpu, it_old, old_gu);
                stage("old_down"); t_old_dn = time_ms(&gpu, it_old, old_down);
            }
            if run_new {
                stage("cvt"); t_cvt = time_ms(&gpu, it_new, cvt);
                stage("new_gu"); t_new_gu = time_ms(&gpu, it_new, new_gu);
                stage("new_down"); t_new_dn = time_ms(&gpu, it_new, new_down);
            }
            stage("done");
            let old = t_old_gu + t_old_dn;
            let new = t_cvt + t_new_gu + t_new_dn;
            let tiles_n = r.tiles.len() / 3;
            println!("BENCH {name} m={m} pairs={np} tiles={tiles_n}: old gate_up {t_old_gu:.3} ms + down {t_old_dn:.3} ms = {old:.3} ms | \
                      new cvt {t_cvt:.3} + gate_up {t_new_gu:.3} + down {t_new_dn:.3} = {new:.3} ms | speedup {:.2}x",
                     old / new);
            // Gate/up math: 2 matrices x 2 x N_FF x HID flop per pair; down 2 x HID x N_FF.
            let gflop_gu = 4.0 * (np * N_FF * HID) as f64 / 1e9;
            let gflop_dn = 2.0 * (np * N_FF * HID) as f64 / 1e9;
            println!("BENCH {name} m={m}: new gate_up {:.1} TFLOPS, new down {:.1} TFLOPS",
                     gflop_gu / t_new_gu, gflop_dn / t_new_dn);

            if !(run_old && run_new) { continue; }
            // Agreement (positive proof the new path computes the same layer output).
            let mut ho = vec![0f32; np * HID];
            let mut hn = vec![0f32; np * HID];
            out_old.copy_to_host(&mut ho).unwrap();
            out_new.copy_to_host(&mut hn).unwrap();
            let (mut on, mut oo, mut nn) = (0f64, 0f64, 0f64);
            for (a, b) in ho.iter().zip(&hn) {
                let (a, b) = (*a as f64, *b as f64);
                assert!(b.is_finite(), "new path non-finite");
                on += a * b;
                oo += a * a;
                nn += b * b;
            }
            let cos = on / (oo.sqrt() * nn.sqrt()).max(1e-30);
            println!("BENCH {name} m={m}: old-vs-new down output cosine {cos:.6}");
            assert!(cos >= 0.999, "{name} m={m}: old-vs-new cosine {cos}");
        }
    }
}

fn fnv64(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x0100_0000_01b3); }
    h
}

/// Shape sweep of the fused KD-6 gate/up path (nrows 640 = the LGRF persistent-grid kernel) for cross-build
/// bit identity: per (dtype, case) one `KD6-SWEEP ... hash=<fnv64>` line, a pure function of the inputs, so two
/// builds print equal hashes iff their outputs are byte-identical (with `KD6_SWEEP_DUMP=<dir>` the raw outputs
/// are also written there for a `cmp`). Cases: n_tiles 1..17 around the 16-tile sorted head (incl. a same-slot
/// pair straddling tiles 15/16 and one in the tail), random slot counts (partial last tiles, odd same-slot runs,
/// null slots in the head and in the tail), top-k routing up to ~1100 tiles; launched back to back across cases
/// and dtypes with no host sync in between (ticket reuse across launches), then every case re-launched alone and
/// compared (run-to-run). Checks per case: rows past the last pair keep the sentinel, null-slot rows are +0, no
/// live row keeps the sentinel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd6_gate_up_dpas_sweep_hash() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SENT: u16 = 0x7FA5;
    const NBUF: usize = 6; // distinct weight matrices per dtype; slot s reads gate s % NBUF, up (s + 1) % NBUF
    const MX: usize = 8192; // activation rows
    let dump = std::env::var("KD6_SWEEP_DUMP").ok();
    let mut rng = Rng::new(554);
    let xb: Vec<u16> = rng.f32s(MX * HID).iter().map(|&v| bf16_bits(v)).collect();
    let dx = upload(&gpu, &xb);

    // Case list: (name, routing, null slots).
    let mut cases: Vec<(String, Routing, Vec<usize>)> = Vec::new();
    for nt in 1..=17usize {
        let counts: Vec<usize> = (0..nt).map(|_| 1 + rng.below(64)).collect();
        let r = routing_from_counts(&mut rng, &counts, MX, TILE);
        cases.push((format!("single{nt}"), r, vec![]));
    }
    {
        let mut c = vec![10usize; 15];
        c.push(100); // slot 15: tiles 15 (64) + 16 (36), pair straddles the head boundary
        let r = routing_from_counts(&mut rng, &c, MX, TILE);
        cases.push(("straddle15".into(), r, vec![]));
        let mut c = vec![10usize; 16];
        c.push(100); // slot 16: tiles 16 + 17, a pair in the tail
        c.push(190); // slot 17: 64 + 64 + 62, odd run in the tail
        let r = routing_from_counts(&mut rng, &c, MX, TILE);
        cases.push(("tailpair".into(), r, vec![3, 16]));
    }
    for (i, &ns) in [3usize, 9, 16, 17, 31, 64, 200].iter().enumerate() {
        let counts: Vec<usize> = (0..ns).map(|_| 1 + rng.below(300)).collect();
        let r = routing_from_counts(&mut rng, &counts, MX, TILE);
        let nulls = if ns > 4 { vec![1, ns - 2] } else { vec![] };
        cases.push((format!("rand{i}_s{ns}"), r, nulls));
    }
    for &(m, k, ne) in &[(1usize, 8usize, 64usize), (7, 10, 64), (300, 10, 64), (2048, 10, 64), (8192, 8, 64), (4096, 10, 48)] {
        let (r, _) = routing_topk(&mut rng, m, k, ne, TILE);
        cases.push((format!("topk_m{m}_k{k}_e{ne}"), r, vec![]));
    }

    for &(dtype, name, bb) in &IQ_FORMATS {
        let bufs: Vec<_> = (0..NBUF)
            .map(|_| (upload(&gpu, &gen_iq(&mut rng, dtype, bb, N_FF, HID)), upload(&gpu, &gen_iq(&mut rng, dtype, bb, N_FF, HID))))
            .collect();
        // Per case device inputs, then all launches back to back (no host sync), then read back.
        struct Dev { dgp: DeviceBuffer<u64>, dup: DeviceBuffer<u64>, dt: DeviceBuffer<i32>, dti: DeviceBuffer<i32>, dy: DeviceBuffer<u16>, rows: usize, nt: i32 }
        let devs: Vec<Dev> = cases.iter().map(|(_, r, nulls)| {
            let n_slots = r.slot_of.iter().copied().max().unwrap_or(0) + 1;
            let mut gp: Vec<u64> = (0..n_slots).map(|s| bufs[s % NBUF].0.as_ptr() as u64).collect();
            let up: Vec<u64> = (0..n_slots).map(|s| bufs[(s + 1) % NBUF].1.as_ptr() as u64).collect();
            for &s in nulls { if s < n_slots { gp[s] = 0; } }
            let rows = r.n_pairs + 2;
            Dev { dgp: upload(&gpu, &gp), dup: upload(&gpu, &up), dt: upload(&gpu, &r.tiles), dti: upload(&gpu, &r.tok_idx),
                  dy: upload(&gpu, &vec![SENT; rows * N_FF]), rows, nt: (r.tiles.len() / 3) as i32 }
        }).collect();
        let launch = |d: &Dev| {
            let rc = unsafe {
                laiath_esimd_moe_gate_up_swiglu_iq_dpas(dtype as i32, d.dgp.as_ptr() as *const *const u8,
                    d.dup.as_ptr() as *const *const u8, d.dt.as_ptr(), d.nt, d.dti.as_ptr(), dx.as_ptr(),
                    d.dy.as_mut_ptr(), N_FF as i32, HID as i32)
            };
            assert_eq!(rc, 0, "{name} sweep rc");
        };
        for d in &devs { launch(d); }
        gpu.sync();
        for (ci, ((cname, r, nulls), d)) in cases.iter().zip(&devs).enumerate() {
            let mut h = vec![0u16; d.rows * N_FF];
            d.dy.copy_to_host(&mut h).unwrap();
            assert!(h[r.n_pairs * N_FF..].iter().all(|&v| v == SENT), "{name} {cname}: a row past the last pair was written");
            for i in 0..r.n_pairs {
                let row = &h[i * N_FF..(i + 1) * N_FF];
                if nulls.contains(&r.slot_of[i]) {
                    assert!(row.iter().all(|&v| v == 0), "{name} {cname}: null-slot pair {i} not +0");
                } else {
                    assert!(row.iter().all(|&v| v != SENT), "{name} {cname}: live pair {i} not fully written");
                }
            }
            let bytes = u16_bytes(&h);
            // Run-to-run: the same case alone again (sentinel refill) must give the same bytes.
            d.dy.copy_from_host(&vec![SENT; d.rows * N_FF]).unwrap();
            launch(d);
            gpu.sync();
            let mut h2 = vec![0u16; d.rows * N_FF];
            d.dy.copy_to_host(&mut h2).unwrap();
            assert!(h2 == h, "{name} {cname}: re-launch differs from the back-to-back launch");
            println!("KD6-SWEEP dt={name} case={ci:02}_{cname} tiles={} pairs={} hash={:016x}", d.nt, r.n_pairs, fnv64(&bytes));
            if let Some(dir) = &dump {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(format!("{dir}/{name}_{ci:02}_{cname}.bin"), &bytes).unwrap();
            }
        }
    }
    println!("*** PASS kd6 dpas gate/up sweep ***");
}
