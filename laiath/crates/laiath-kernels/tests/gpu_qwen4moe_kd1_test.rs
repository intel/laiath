// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe KD1 kernel contracts (task 12-05-qwen4-35b-a3b-s1-quality, kd/KD1-design.md
//! field 10 and Part C; WP-KD1T). S1 covers E1 and E3 only (d-q4m-s1-kd1-route); E2 tests
//! (V-E2a/b, V-route-pf) are not written in S1.
//!
//! `kd1_e1_contracts`: V-E1a (E1 vs `laiath_dequant_matvec_iq4_xs` on the expert slice + host
//! f64 oracle over `laiath_model::dequant_ref` IQ4_XS), V-E1b (shapes, repeated / boundary /
//! invalid ids), V-route (E1 -> Q5_K batched down -> weighted sum vs host f64 MoE) and the
//! in-run R2R of E1 (m = 1, 4; 3 launches byte-equal).
//! `kd1_e3_contracts`: V-E3a (E3 byte-equal to `laiath_qwen4exp_sparse_fa_m` at 24 q / 2 kv),
//! V-E3b (E3 at 16 q / 2 kv vs a host f64 reference over the same selected cells).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --test gpu_qwen4moe_kd1_test -- --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_xs;
use laiath_kernels::elementwise_q4_0::laiath_dequant_matvec_q5_k_batched;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_sparse_fa_m, n_sel, sel_stride, sparse_fa_scratch_floats, KPOOL,
};
use laiath_kernels::qwen4moe::{laiath_moe_iq4xs_gate_up_swiglu_rows_f32, laiath_qwen4moe_sparse_fa_m};
use laiath_model::dequant_ref::dequant_row;
use laiath_model::reference::dequant::dequantize_q5_k;

// `GpuDevice` drop calls `laiath_gpu_shutdown()` unconditionally (process-global queue, no
// refcount): under the default parallel runner the first test to finish tears the queue down
// under the other. Serialize the GPU tests of this binary; the guard is taken before
// `GpuDevice::init` so the device drops first.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// KD1 field 10 fixture: IQ4_XS AOS experts, n_experts 256, n 512, k_dim 2048.
const N_EXPERTS: usize = 256;
const N: usize = 512;
const K_DIM: usize = 2048;
const TOPK: usize = 8;
const IQ4_BLK: usize = 136;
const IQ4_ROW_BYTES: usize = K_DIM / 256 * IQ4_BLK;
const EXPERT_STRIDE: usize = N * IQ4_ROW_BYTES;
// Q5_K down: hidden rows x N columns per expert.
const HID: usize = 2048;
const Q5_BLK: usize = 176;
const Q5_EXPERT_STRIDE: usize = HID * (N / 256) * Q5_BLK;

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
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn normals(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.normal()).collect() }
    /// Positive normal fp16 with d in [2^-10, 2^-6).
    fn f16_small(&mut self) -> u16 {
        let e = 5 + (self.next() % 4) as u16; // biased exponent 5..=8 -> 2^-10 .. 2^-7
        ((e << 10) | (self.next() & 0x3FF) as u16) as u16
    }
    fn random_bytes(&mut self, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
}

fn gen_iq4xs_experts(rng: &mut Rng) -> Vec<u8> {
    let mut w = rng.random_bytes(N_EXPERTS * EXPERT_STRIDE);
    for blk in w.chunks_mut(IQ4_BLK) {
        blk[..2].copy_from_slice(&rng.f16_small().to_le_bytes());
    }
    w
}

fn gen_q5k_experts(rng: &mut Rng) -> Vec<u8> {
    let mut w = rng.random_bytes(N_EXPERTS * Q5_EXPERT_STRIDE);
    for blk in w.chunks_mut(Q5_BLK) {
        blk[..2].copy_from_slice(&rng.f16_small().to_le_bytes());
        blk[2..4].copy_from_slice(&rng.f16_small().to_le_bytes());
    }
    w
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    if !v.is_empty() { d.copy_from_host(v).expect("h2d"); }
    d
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn silu_mul(g: f32, u: f32) -> f32 { (g / (1.0 + (-g).exp())) * u }

struct Experts {
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    gh: Vec<u8>,
    uh: Vec<u8>,
}

impl Experts {
    fn new(gpu: &GpuDevice, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let gh = gen_iq4xs_experts(&mut rng);
        let uh = gen_iq4xs_experts(&mut rng);
        Experts { gate: upload(gpu, &gh), up: upload(gpu, &uh), gh, uh }
    }
    /// E1 launch: act[n_rows * N], row r = token r / k, expert row_exp[r].
    fn run_e1(&self, x: &DeviceBuffer<f32>, ids: &DeviceBuffer<i32>, act: &DeviceBuffer<f32>, n_rows: usize, k: usize) -> i32 {
        unsafe {
            laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
                self.gate.as_ptr(), self.up.as_ptr(), EXPERT_STRIDE as i64, x.as_ptr(), ids.as_ptr(), act.as_mut_ptr(),
                n_rows as i32, N as i32, K_DIM as i32, k as i32, N_EXPERTS as i32)
        }
    }
    /// Reference rows from the existing dense IQ4_XS matvec on the expert slice (bit-identity contract).
    fn matvec_ref(&self, gpu: &GpuDevice, e: usize, x_t: *const f32, scratch: &DeviceBuffer<f32>) -> Vec<f32> {
        let one = |w: &DeviceBuffer<u8>| {
            let rc = unsafe {
                laiath_dequant_matvec_iq4_xs(w.as_ptr().add(e * EXPERT_STRIDE), x_t, scratch.as_mut_ptr(), N as i32, K_DIM as i32)
            };
            assert_eq!(rc, 0, "laiath_dequant_matvec_iq4_xs rc");
            gpu.sync();
            d2h(scratch, N)
        };
        let g = one(&self.gate);
        let u = one(&self.up);
        g.iter().zip(&u).map(|(&g, &u)| silu_mul(g, u)).collect()
    }
    /// Scalar f64 oracle over `dequant_ref` IQ4_XS: (act f64 [N]).
    fn oracle_act(&self, e: usize, x_t: &[f32]) -> Vec<f64> {
        let mat = |bytes: &[u8]| -> Vec<f64> {
            let mut row = vec![0f32; K_DIM];
            (0..N).map(|i| {
                let off = e * EXPERT_STRIDE + i * IQ4_ROW_BYTES;
                dequant_row(23, &bytes[off..off + IQ4_ROW_BYTES], &mut row).expect("dequant_row IQ4_XS");
                row.iter().zip(x_t).map(|(&w, &x)| w as f64 * x as f64).sum::<f64>()
            }).collect()
        };
        let (g, u) = (mat(&self.gh), mat(&self.uh));
        g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect()
    }
}

/// max over elements of |a - b| / |b| (b == 0 requires a == 0).
fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let mut w = 0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64 - y as f64).abs();
        if y == 0.0 { if x != 0.0 { return f64::INFINITY; } } else { w = w.max(d / (y as f64).abs()); }
    }
    w
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd1_e1_contracts() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let fx = Experts::new(&gpu, 0xE1);
    let mut rng = Rng::new(0xE1E1);
    let scratch = gpu.alloc::<f32>(N).unwrap();

    // ---- V-E1a: 4 random (t, e) pairs of an m = 4, k = 8 call -----------------------------------
    {
        let (m, k) = (4usize, TOPK);
        let rows = m * k;
        let x = rng.normals(m * K_DIM);
        let ids: Vec<i32> = (0..rows).map(|_| (rng.next() % N_EXPERTS as u64) as i32).collect();
        let (dx, di) = (upload(&gpu, &x), upload(&gpu, &ids));
        let act = gpu.alloc::<f32>(rows * N).unwrap();
        assert_eq!(fx.run_e1(&dx, &di, &act, rows, k), 0, "E1 rc");
        let got = d2h(&act, rows * N);
        for pick in 0..4 {
            let r = (rng.next() % rows as u64) as usize;
            let (t, e) = (r / k, ids[r] as usize);
            let want = fx.matvec_ref(&gpu, e, unsafe { dx.as_ptr().add(t * K_DIM) }, &scratch);
            let row = &got[r * N..(r + 1) * N];
            let rel = max_rel(row, &want);
            let cos_ref = cosine(&row.iter().map(|&v| v as f64).collect::<Vec<_>>(), &want.iter().map(|&v| v as f64).collect::<Vec<_>>());
            let oracle = fx.oracle_act(e, &x[t * K_DIM..(t + 1) * K_DIM]);
            let cos_or = cosine(&row.iter().map(|&v| v as f64).collect::<Vec<_>>(), &oracle);
            println!("  V-E1a pair {pick}: row {r} (t={t} e={e}): max rel {rel:.3e} cos(ref) {cos_ref:.9} cos(oracle) {cos_or:.9}");
            assert!(rel <= 1e-5, "V-E1a row {r}: max rel err {rel:e} > 1e-5");
            assert!(cos_ref >= 0.99999, "V-E1a row {r}: cosine vs matvec ref {cos_ref}");
            assert!(cos_or >= 0.9999, "V-E1a row {r}: cosine vs scalar oracle {cos_or}");
        }
        println!("  V-E1a: PASS");
    }

    // ---- V-E1b: shapes, repeated ids, ids 0 / 255, one 256 and one -1 -> zero rows ----------------
    for &m in &[1usize, 2, 4, 37, 63, 64] {
        let k = TOPK;
        let rows = m * k;
        let x = rng.normals(m * K_DIM);
        let mut ids: Vec<i32> = (0..rows).map(|_| (rng.next() % N_EXPERTS as u64) as i32).collect();
        ids[0] = 0; ids[1] = 255; ids[2] = 7; ids[3] = 7; ids[4] = 256; ids[5] = -1;
        let l = (m - 1) * k;
        ids[l + 6] = 255; ids[l + 7] = 0;
        if m > 1 { ids[l + 1] = 256; ids[l + 2] = -1; }
        let (dx, di) = (upload(&gpu, &x), upload(&gpu, &ids));
        const PAD: usize = 2 * N;
        const SENT: u32 = 0x7FC0_A5A5;
        let act = upload(&gpu, &vec![f32::from_bits(SENT); rows * N + PAD]);
        assert_eq!(fx.run_e1(&dx, &di, &act, rows, k), 0, "V-E1b m={m}: E1 rc");
        let got = d2h(&act, rows * N + PAD);
        assert!(got[rows * N..].iter().all(|v| v.to_bits() == SENT), "V-E1b m={m}: wrote past row n_rows");
        let (mut worst, mut zero_rows) = (0f64, 0usize);
        for r in 0..rows {
            let row = &got[r * N..(r + 1) * N];
            if ids[r] < 0 || ids[r] as usize >= N_EXPERTS {
                assert!(row.iter().all(|v| v.to_bits() == 0), "V-E1b m={m} row {r} (id {}): not +0.0", ids[r]);
                zero_rows += 1;
                continue;
            }
            let want = fx.matvec_ref(&gpu, ids[r] as usize, unsafe { dx.as_ptr().add(r / k * K_DIM) }, &scratch);
            let rel = max_rel(row, &want);
            assert!(rel <= 1e-5, "V-E1b m={m} row {r} (e={}): max rel err {rel:e}", ids[r]);
            worst = worst.max(rel);
        }
        assert!(zero_rows >= 2, "V-E1b m={m}: expected the 256 and -1 rows");
        println!("  V-E1b m={m}: {rows} rows, {zero_rows} zero rows, worst rel {worst:.3e}: PASS");
    }

    // ---- V-route: E1 -> Q5_K batched down -> weighted sum vs host f64 MoE --------------------------
    {
        let down_h = gen_q5k_experts(&mut Rng::new(0xD0));
        let down = upload(&gpu, &down_h);
        // Route over a pool of 16 distinct experts (incl. 0 and 255) to keep the host oracle small.
        let mut pool: Vec<i32> = vec![0, 255];
        while pool.len() < 16 {
            let e = (rng.next() % N_EXPERTS as u64) as i32;
            if !pool.contains(&e) { pool.push(e); }
        }
        for &m in &[1usize, 4, 37] {
            let k = TOPK;
            let nb = m * k;
            let x = rng.normals(m * K_DIM);
            let ids: Vec<i32> = (0..nb).map(|_| pool[(rng.next() % pool.len() as u64) as usize]).collect();
            let mut w = vec![0f32; nb];
            for t in 0..m {
                let raw: Vec<f32> = (0..k).map(|_| 0.1 + (rng.unit() + 1.0)).collect();
                let s: f32 = raw.iter().sum();
                for j in 0..k { w[t * k + j] = raw[j] / s; }
            }
            let (dx, di) = (upload(&gpu, &x), upload(&gpu, &ids));
            let act = gpu.alloc::<f32>(nb * N).unwrap();
            let dout = gpu.alloc::<f32>(nb * HID).unwrap();
            assert_eq!(fx.run_e1(&dx, &di, &act, nb, k), 0, "V-route m={m}: E1 rc");
            let rc = unsafe {
                laiath_dequant_matvec_q5_k_batched(down.as_ptr(), di.as_ptr(), Q5_EXPERT_STRIDE as i64, act.as_ptr(),
                    dout.as_mut_ptr(), HID as i32, N as i32, nb as i32)
            };
            assert_eq!(rc, 0, "V-route m={m}: Q5_K batched down rc");
            let down_out = d2h(&dout, nb * HID);
            // Weighted sum (host, f64) of the device down outputs.
            let got: Vec<Vec<f64>> = (0..m).map(|t| {
                (0..HID).map(|h| (0..k).map(|j| w[t * k + j] as f64 * down_out[(t * k + j) * HID + h] as f64).sum()).collect()
            }).collect();
            let checked: Vec<usize> = if m <= 4 { (0..m).collect() } else { vec![0, m / 2, m - 1] };
            for &t in &checked {
                let mut want = vec![0f64; HID];
                for j in 0..k {
                    let e = ids[t * k + j] as usize;
                    let a = fx.oracle_act(e, &x[t * K_DIM..(t + 1) * K_DIM]);
                    let mut blk = vec![0f64; 256];
                    for h in 0..HID {
                        let mut acc = 0f64;
                        for b in 0..N / 256 {
                            let off = e * Q5_EXPERT_STRIDE + (h * (N / 256) + b) * Q5_BLK;
                            dequantize_q5_k(&down_h[off..off + Q5_BLK], &mut blk);
                            acc += blk.iter().zip(&a[b * 256..(b + 1) * 256]).map(|(&wv, &av)| wv * av).sum::<f64>();
                        }
                        want[h] += w[t * k + j] as f64 * acc;
                    }
                }
                let cos = cosine(&got[t], &want);
                println!("  V-route m={m} t={t}: cosine {cos:.9}");
                assert!(got[t].iter().all(|v| v.is_finite()), "V-route m={m} t={t}: non-finite");
                assert!(cos >= 0.9999, "V-route m={m} t={t}: cosine {cos} < 0.9999");
            }
        }
        println!("  V-route: PASS");
    }

    // ---- In-run R2R: E1 m = 1, 4 byte-equal over 3 launches (output allocated once, not zeroed) ----
    for &m in &[1usize, 4] {
        let k = TOPK;
        let rows = m * k;
        let x = rng.normals(m * K_DIM);
        let ids: Vec<i32> = (0..rows).map(|_| (rng.next() % N_EXPERTS as u64) as i32).collect();
        let (dx, di) = (upload(&gpu, &x), upload(&gpu, &ids));
        let act = gpu.alloc::<f32>(rows * N).unwrap();
        r2r_util::assert_r2r_bitexact(3, || {
            assert_eq!(fx.run_e1(&dx, &di, &act, rows, k), 0, "R2R m={m}: E1 rc");
            f32_bytes(&d2h(&act, rows * N))
        });
        println!("  R2R in-run E1 m={m}: byte-equal over 3 launches");
    }
    println!("*** PASS (KD1 E1: V-E1a, V-E1b, V-route, in-run R2R) ***");
}

// ---------------------------------------------------------------------------
// E3 sparse paged GQA FA
// ---------------------------------------------------------------------------

const HD: usize = 256;
const NKV: usize = 2;
const KV_STRIDE: usize = NKV * HD;
const PAGE: usize = 64;
const N_RANKS: usize = 2;
const FA_RANK: usize = 1;
const TOP_G: usize = 512;
const CTX: usize = 5100; // covers pos_start 5000 + m 37

fn n_blocks() -> usize { CTX.div_ceil(PAGE) + 3 }

fn block_table() -> Vec<i32> {
    let nb = n_blocks();
    (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect()
}

fn row_of(bt: &[i32], pos: usize) -> usize {
    (FA_RANK * n_blocks() + bt[pos / PAGE] as usize) * PAGE + pos % PAGE
}

/// Top min(n_vis, top_g) groups by (score desc, group asc), ascending, expanded to cells + tail.
fn cpu_select(sc: &[f32], pos: usize, top_g: usize) -> Vec<i32> {
    let n_vis = (pos + 1) / KPOOL;
    let mut g: Vec<usize> = (0..n_vis).collect();
    if n_vis > top_g {
        g.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
        g.truncate(top_g);
        g.sort();
    }
    let mut out: Vec<i32> = g.iter().flat_map(|&x| (0..KPOOL).map(move |i| (KPOOL * x + i) as i32)).collect();
    for i in 0..(pos + 1) % KPOOL { out.push((KPOOL * n_vis + i) as i32); }
    out
}

type FaFn = unsafe fn(
    *const f32, *const u16, *const u16, *const i32, i32, i32, i32, i32,
    *const i32, i32, i32, i32, i32, i32, i32, f32, *mut f32, *mut f32, *mut f32) -> i32;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd1_e3_contracts() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0xE3);
    let bt = block_table();
    let nb = n_blocks();
    let pool_rows = N_RANKS * nb * PAGE;
    let mut kp = vec![0u16; pool_rows * KV_STRIDE];
    let mut vp = vec![0u16; pool_rows * KV_STRIDE];
    for pos in 0..CTX {
        let r = row_of(&bt, pos) * KV_STRIDE;
        for i in 0..KV_STRIDE {
            kp[r + i] = bf16_bits(rng.unit());
            vp[r + i] = bf16_bits(rng.unit());
        }
    }
    let d_bt = upload(&gpu, &bt);
    let d_k = upload(&gpu, &kp);
    let d_v = upload(&gpu, &vp);
    let scale = 1.0 / (HD as f32).sqrt();
    let ld_sel = sel_stride(TOP_G);
    let n_groups_max = CTX / KPOOL + 1;

    let run_fa = |f: FaFn, nh: usize, p0: usize, m: usize, d_q: &DeviceBuffer<f32>, d_sel: &DeviceBuffer<i32>| -> Vec<f32> {
        let (na, nm) = sparse_fa_scratch_floats(m, nh, TOP_G);
        let (d_pa, d_pm) = (gpu.alloc::<f32>(na).unwrap(), gpu.alloc::<f32>(nm).unwrap());
        let d_out = gpu.alloc::<f32>(m * nh * HD).unwrap();
        let rc = unsafe {
            f(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), FA_RANK as i32, nb as i32, PAGE as i32,
              KV_STRIDE as i32, d_sel.as_ptr(), ld_sel as i32, p0 as i32, m as i32, TOP_G as i32, nh as i32,
              NKV as i32, scale, d_out.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr())
        };
        assert_eq!(rc, 0, "sparse_fa rc (nh={nh} p0={p0} m={m})");
        d2h(&d_out, m * nh * HD)
    };
    let make_sel = |rng: &mut Rng, p0: usize, m: usize| -> Vec<i32> {
        let mut sel = vec![-1i32; m * ld_sel];
        for t in 0..m {
            let sc: Vec<f32> = (0..n_groups_max).map(|_| rng.unit().abs()).collect();
            let s = cpu_select(&sc, p0 + t, TOP_G);
            sel[t * ld_sel..t * ld_sel + s.len()].copy_from_slice(&s);
        }
        sel
    };

    // ---- V-E3a: E3 byte-equal to the Flash Next entry at 24 q / 2 kv ------------------------------
    for &(p0, m) in &[(0usize, 1usize), (5000, 1), (0, 37), (5000, 37)] {
        let nh = 24;
        let sel = make_sel(&mut rng, p0, m);
        let q: Vec<f32> = (0..m * nh * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let new = run_fa(laiath_qwen4moe_sparse_fa_m, nh, p0, m, &d_q, &d_sel);
        let old = run_fa(laiath_qwen4exp_sparse_fa_m, nh, p0, m, &d_q, &d_sel);
        assert!(new.iter().all(|v| v.is_finite()), "V-E3a p0={p0} m={m}: non-finite");
        let ndiff = new.iter().zip(&old).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(ndiff, 0, "V-E3a p0={p0} m={m}: E3 differs from laiath_qwen4exp_sparse_fa_m at {ndiff} elements");
        println!("  V-E3a 24/2 p0={p0} m={m}: byte-equal ({} floats): PASS", new.len());
    }

    // ---- V-E3b: E3 at 16 q / 2 kv vs host f64 over the same selected cells -------------------------
    for &(p0, m) in &[(5000usize, 1usize), (0, 37), (5000, 37)] {
        let nh = 16;
        let sel = make_sel(&mut rng, p0, m);
        let q: Vec<f32> = (0..m * nh * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let out = run_fa(laiath_qwen4moe_sparse_fa_m, nh, p0, m, &d_q, &d_sel);
        assert!(out.iter().all(|v| v.is_finite()), "V-E3b p0={p0} m={m}: non-finite");
        let (mut worst_cos, mut worst_abs) = (1f64, 0f64);
        for t in 0..m {
            let ns = n_sel(p0 + t, TOP_G);
            let cells = &sel[t * ld_sel..t * ld_sel + ns];
            for h in 0..nh {
                let kvh = h / (nh / NKV);
                let qh = &q[(t * nh + h) * HD..(t * nh + h + 1) * HD];
                let s: Vec<f64> = cells.iter().map(|&c| {
                    let r = row_of(&bt, c as usize) * KV_STRIDE + kvh * HD;
                    (0..HD).map(|i| qh[i] as f64 * bf16_val(kp[r + i]) as f64).sum::<f64>() * scale as f64
                }).collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let wts: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let l: f64 = wts.iter().sum();
                let mut o = vec![0f64; HD];
                for (j, &c) in cells.iter().enumerate() {
                    let r = row_of(&bt, c as usize) * KV_STRIDE + kvh * HD;
                    for i in 0..HD { o[i] += wts[j] / l * bf16_val(vp[r + i]) as f64; }
                }
                let g: Vec<f64> = out[(t * nh + h) * HD..(t * nh + h + 1) * HD].iter().map(|&v| v as f64).collect();
                let cos = cosine(&g, &o);
                let mabs = g.iter().zip(&o).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
                assert!(cos >= 0.9999, "V-E3b p0={p0} m={m} t={t} head {h}: cosine {cos}");
                assert!(mabs <= 2e-3, "V-E3b p0={p0} m={m} t={t} head {h}: max abs {mabs:e}");
                worst_cos = worst_cos.min(cos);
                worst_abs = worst_abs.max(mabs);
            }
        }
        println!("  V-E3b 16/2 p0={p0} m={m}: worst cosine {worst_cos:.8} worst max-abs {worst_abs:.3e}: PASS");
    }
    println!("*** PASS (KD1 E3: V-E3a, V-E3b) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
