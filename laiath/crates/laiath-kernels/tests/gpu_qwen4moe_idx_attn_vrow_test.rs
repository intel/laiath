// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! m-row MTP / DFlash verify indexer + sparse FA, positional XMX variant (`laiath_qwen4moe_idx_attn_vrow`,
//! sycl/esimd_qwen4moe_idx_attn_vrow.cpp, `LAIATH_Q4M_VERIFY_IDXV=1`), against the numeric contract of the verify
//! m-row kernels (NOT bit-equal to AR):
//!   (a) output within the oracle tolerance: per case, max |vrow - f64 oracle| <= 10 x max |AR - f64 oracle| + 1e-7
//!       ("same order as the m = 1 kernel"; XMX f32 accumulation of S = Q K^T is the main term)
//!       (the f64 host oracle attends exactly the AR-selected cells); no non-finite values;
//!   (b) selected set of every row == the AR one (read back from the scratch), index-pool writes == AR bitwise;
//!   (c) row t bitwise independent of m (1..8), of the window start and of the other rows' contents;
//!   (d) run-to-run bitwise (same input, same m), tickets reset after every call.
//! Fixture and cases as gpu_qwen4moe_idx_attn_mrow2_test.rs (real indexer weights of FA layers 3 and 39 from
//! `LAIATH_Q4M_GGUF`). The AR m = 1 kernel and its tests are untouched.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release
//!     --test gpu_qwen4moe_idx_attn_vrow_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::bf16w::laiath_bf16w_gemm_f32io;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::laiath_qwen4exp_idx_kwrite_pool_m;
use laiath_kernels::qwen4moe::{
    idx_attn_decode_scratch, idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_idx_attn_decode,
};
use laiath_kernels::qwen4moe_idx_attn_mrow2::{laiath_qwen4moe_idx_attn_mrow2, IDX_MROW2_RPT, IDX_MROW2_SPLIT};
use laiath_kernels::qwen4moe_idx_attn_vrow::{
    idx_attn_vrow_scratch, laiath_qwen4moe_idx_attn_vrow, IDX_ATTN_VROW_FLROW, IDX_ATTN_VROW_FL_BYTE,
    IDX_ATTN_VROW_MAX, IDX_ATTN_VROW_SEL_BYTE, IDX_ATTN_VROW_VPOS_MAX,
};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const KVS: usize = NKV * HD;
const PAGE: usize = 64;
const TOP_G: usize = 512;
const MAX_CTX: usize = 32_768;
const NB: usize = MAX_CTX / PAGE;
const ROWS: usize = NB * PAGE;
const IDX_ROW: usize = 256;
const QD: usize = 512;
const KD: usize = 128;
const N_ROT: i32 = 64;
const FREQ: f32 = 1.0e7;
const EPS: f32 = 1e-6;
const DT_BF16: u32 = 30;
const DT_F32: u32 = 0;
const HIST_CHUNK: usize = 4096;
const OUT_ROW: usize = NH * HD;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn bf16(v: f32) -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 }

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

fn read_tensor(gguf: &GgufFile, name: &str, dtype: u32, nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

fn u16s(b: &[u8]) -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() }
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

struct Layer {
    iq: DeviceBuffer<u16>,
    ik: DeviceBuffer<u16>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
}

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.indexer.{s}.weight");
    Layer {
        iq: upload(gpu, &u16s(&read_tensor(gguf, &n("q_proj"), DT_BF16, QD * HIDDEN * 2))),
        ik: upload(gpu, &u16s(&read_tensor(gguf, &n("k_proj"), DT_BF16, KD * HIDDEN * 2))),
        qn: upload(gpu, &f32s(&read_tensor(gguf, &n("q_norm"), DT_F32, KD * 4))),
        kn: upload(gpu, &f32s(&read_tensor(gguf, &n("k_norm"), DT_F32, KD * 4))),
    }
}


/// Index-pool history of every position < MAX_CTX: raw keys Wk . x_t, pooled by the production kwrite.
fn history_pool(gpu: &GpuDevice, w: &Layer, d_bt: &DeviceBuffer<i32>, seed: u64) -> Vec<u16> {
    let pool = upload(gpu, &vec![0u16; ROWS * IDX_ROW]);
    let d_xh = gpu.alloc::<f32>(HIST_CHUNK * HIDDEN).unwrap();
    let d_kh = gpu.alloc::<f32>(HIST_CHUNK * KD).unwrap();
    let mut rng = Rng::new(seed);
    // 8 x blocks (32768 positions), reused with period 32768 (host RNG time); rope makes every pooled key distinct.
    let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..HIST_CHUNK * HIDDEN).map(|_| rng.normal()).collect()).collect();
    for c in 0..MAX_CTX / HIST_CHUNK {
        d_xh.copy_from_host(&xs[c % 8]).unwrap();
        unsafe {
            assert_eq!(laiath_bf16w_gemm_f32io(w.ik.as_ptr(), d_xh.as_ptr(), d_kh.as_mut_ptr(), HIST_CHUNK as i32,
                KD as i32, HIDDEN as i32, 0), 0);
            assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(pool.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32,
                (c * HIST_CHUNK) as i32, HIST_CHUNK as i32, d_kh.as_ptr(), w.kn.as_ptr(), N_ROT, FREQ, EPS), 0);
        }
        gpu.sync();
    }
    d2h(&pool, ROWS * IDX_ROW)
}


fn open() -> (GgufFile, GpuDevice) {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    (GgufFile::open(&path).expect("open gguf"), GpuDevice::init().expect("GPU init"))
}

struct Fixture {
    gpu: GpuDevice,
    layers: Vec<(usize, Layer, Vec<u16>)>,
    bt: DeviceBuffer<i32>,
    kp: DeviceBuffer<u16>,
    vp: DeviceBuffer<u16>,
    hkp: Vec<u16>,
    hvp: Vec<u16>,
}

fn fixture(layer_ids: &[usize]) -> Fixture {
    let (gguf, gpu) = open();
    let mut rng = Rng::new(0x1DA7_4D52);
    let mut pages: Vec<i32> = (0..NB as i32).collect();
    for i in (1..pages.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        pages.swap(i, j);
    }
    let bt = upload(&gpu, &pages);
    let hkp = (0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>();
    let hvp = (0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>();
    let (kp, vp) = (upload(&gpu, &hkp), upload(&gpu, &hvp));
    let layers = layer_ids.iter().map(|&l| {
        let w = load_layer(&gpu, &gguf, l);
        let h = history_pool(&gpu, &w, &bt, 0x5EED_0000 + l as u64);
        (l, w, h)
    }).collect();
    Fixture { gpu, layers, bt, kp, vp, hkp, hvp }
}


const SCALE: f32 = 0.0625; // 1 / sqrt(HD)
/// mrow2 scratch: selected physical rows of row t, i32 [5][4096] at this byte offset (esimd_qwen4moe_idx_attn_mrow2.cpp
/// "scratch layout": O_SEL = 32768, SELS = 4096).
const MROW2_SEL_BYTE: usize = 32_768;
const SELS: usize = 4096;

#[allow(clippy::too_many_arguments)]
fn ar_call(w: &Layer, x: *const f32, pool: &DeviceBuffer<u16>, f: &Fixture, fa_q: *const f32, pos: usize,
           out: *mut f32, scr: &DeviceBuffer<f32>, ctr: &DeviceBuffer<u32>) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_decode(
            x, w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(), f.bt.as_ptr(), 0,
            NB as i32, PAGE as i32, fa_q, f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32, ROWS as i32, pos as i32,
            TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS, SCALE, out, scr.as_mut_ptr(),
            ctr.as_mut_ptr())
    }
}

struct Vrow { scr: DeviceBuffer<f32>, ctr: DeviceBuffer<u32>, nu: usize }

fn vrow_new(gpu: &GpuDevice) -> Vrow {
    let (nf, nu) = idx_attn_vrow_scratch(MAX_CTX);
    Vrow { scr: gpu.alloc::<f32>(nf).unwrap(), ctr: upload(gpu, &vec![0u32; nu]), nu }
}

#[allow(clippy::too_many_arguments)]
fn vrow_call(w: &Layer, m: usize, x: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, f: &Fixture,
             fa_q: &DeviceBuffer<f32>, pos: usize, out: &DeviceBuffer<f32>, v: &Vrow) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_vrow(
            m as i32, x.as_ptr(), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
            f.bt.as_ptr(), 0, NB as i32, PAGE as i32, fa_q.as_ptr(), f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32,
            ROWS as i32, pos as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS, SCALE,
            out.as_mut_ptr(), v.scr.as_mut_ptr(), MAX_CTX as i32, v.ctr.as_mut_ptr())
    }
}

fn bf2f(b: u16) -> f64 { f32::from_bits((b as u32) << 16) as f64 }

/// Physical row of position p (fa_rank 0).
fn phys(bt: &[i32], p: usize) -> usize { bt[p / PAGE] as usize * PAGE + p % PAGE }

/// Sorted selected physical rows of vrow row t (call at `pos`), read back from its scratch.
fn vrow_sel(v: &Vrow, bt: &[i32], pos: usize, t: usize) -> Vec<usize> {
    let p = pos + t;
    let nv = (p + 1) / 4;
    let mut r = Vec::new();
    if p < IDX_ATTN_VROW_VPOS_MAX {
        if nv > 0 {
            let fl = DeviceBuffer::<u8>::borrow_bytes(&v.scr, IDX_ATTN_VROW_FL_BYTE + t * IDX_ATTN_VROW_FLROW, nv);
            let fl = d2h(&fl, nv);
            for (g, &b) in fl.iter().enumerate() {
                if b != 0 {
                    r.extend((0..4).map(|i| phys(bt, 4 * g + i)));
                }
            }
        }
        r.extend((4 * nv..=p).map(|q| phys(bt, q)));
    } else {
        let ns = 4 * nv.min(TOP_G) + (p + 1) % 4;
        let s = DeviceBuffer::<i32>::borrow_bytes(&v.scr, IDX_ATTN_VROW_SEL_BYTE + t * SELS * 4, ns);
        r.extend(d2h(&s, ns).iter().map(|&x| x as usize));
    }
    r.sort_unstable();
    r
}

/// f64 host oracle of the sparse FA of one row (q f32 [16][256]) over the selected physical rows.
fn oracle(f: &Fixture, q: &[f32], sel: &[usize]) -> Vec<f64> {
    let mut o = vec![0.0f64; OUT_ROW];
    for h in 0..NH {
        let kvh = h / (NH / NKV);
        let mut sc: Vec<f64> = sel.iter().map(|&r| {
            let k = &f.hkp[r * KVS + kvh * HD..r * KVS + kvh * HD + HD];
            (0..HD).map(|i| q[h * HD + i] as f64 * bf2f(k[i])).sum::<f64>() * SCALE as f64
        }).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut l = 0.0;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            l += *s;
        }
        for (j, &r) in sel.iter().enumerate() {
            let vv = &f.hvp[r * KVS + kvh * HD..r * KVS + kvh * HD + HD];
            for i in 0..HD {
                o[h * HD + i] += sc[j] / l * bf2f(vv[i]);
            }
        }
    }
    o
}

fn max_abs(a: &[f32], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max) }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_vrow_within_tolerance_of_ar() {
    let f = fixture(&[3, 39]);
    let gpu = &f.gpu;
    let hbt = d2h(&f.bt, NB);
    let mut rng = Rng::new(0xA77E_2027);
    let (ar_f, ar_u) = idx_attn_decode_scratch(MAX_CTX);
    let ar_scr = gpu.alloc::<f32>(ar_f).unwrap();
    let ar_ctr = upload(gpu, &vec![0u32; ar_u]);
    let (mr_f, mr_u) = idx_attn_mrow_scratch(MAX_CTX);
    let ld_s = idx_attn_mrow_ld_s(MAX_CTX);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = upload(gpu, &vec![0u32; mr_u]);
    let v = vrow_new(gpu);
    let mm = IDX_ATTN_VROW_MAX;
    let out_a = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let out_b = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let out_r = gpu.alloc::<f32>(OUT_ROW).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // Short rows (positional FA), rows straddling VPOS_MAX = 8192, long rows (rank-chunk FA), every m 1..8.
    let cases: &[(usize, usize)] = &[
        (0, 2), (1, 5), (63, 8), (2046, 3), (2048, 5), (2600, 1), (2600, 2), (2600, 3), (2600, 4), (2600, 5),
        (2600, 6), (2600, 7), (2600, 8), (2751, 4), (4000, 5), (8188, 8), (8190, 3), (8191, 2), (8192, 5),
        (9000, 5), (16383, 5), (30001, 4), (MAX_CTX - 8, 8),
    ];
    let (mut n, mut worst_ratio) = (0usize, 0.0f64);
    for (layer, w, hist) in &f.layers {
        for &(pos, m) in cases {
            let hx = (0..m * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>();
            let hq = (0..m * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>();
            let (x, fq) = (upload(gpu, &hx), upload(gpu, &hq));
            // AR m = 1 chain (reference out + pool); mrow2 m = 1 on the same pool sequence = the AR selection.
            let pool_a = upload(gpu, hist);
            let mut sel_ar = Vec::new();
            for t in 0..m {
                let rc = ar_call(w, unsafe { x.as_ptr().add(t * HIDDEN) }, &pool_a, &f,
                                 unsafe { fq.as_ptr().add(t * OUT_ROW) }, pos + t,
                                 unsafe { out_a.as_mut_ptr().add(t * OUT_ROW) }, &ar_scr, &ar_ctr);
                assert_eq!(rc, 0, "AR call layer {layer} pos {}", pos + t);
            }
            let pool_s = upload(gpu, hist);
            for t in 0..m {
                let rc = unsafe {
                    laiath_qwen4moe_idx_attn_mrow2(
                        1, x.as_ptr().add(t * HIDDEN), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(),
                        pool_s.as_mut_ptr(), f.bt.as_ptr(), 0, NB as i32, PAGE as i32, fq.as_ptr().add(t * OUT_ROW),
                        f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32, ROWS as i32, (pos + t) as i32, TOP_G as i32,
                        NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS, SCALE, out_r.as_mut_ptr(),
                        mr_scr.as_mut_ptr(), ld_s as i32, mr_ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
                };
                assert_eq!(rc, 0, "mrow2 m=1 layer {layer} pos {}", pos + t);
                gpu.sync();
                let p = pos + t;
                let ns = 4 * ((p + 1) / 4).min(TOP_G) + (p + 1) % 4;
                let s = DeviceBuffer::<i32>::borrow_bytes(&mr_scr, MROW2_SEL_BYTE, ns);
                let mut s: Vec<usize> = d2h(&s, ns).iter().map(|&x| x as usize).collect();
                s.sort_unstable();
                sel_ar.push(s);
            }
            gpu.sync();
            let oa = d2h(&out_a, m * OUT_ROW);
            let pa = d2h(&pool_a, ROWS * IDX_ROW);
            assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0),
                    "layer {layer} pos {pos}: AR out degenerate");
            // vrow, one call.
            let pool_b = upload(gpu, hist);
            assert_eq!(vrow_call(w, m, &x, &pool_b, &f, &fq, pos, &out_b, &v), 0, "vrow layer {layer} pos {pos} m {m}");
            gpu.sync();
            let ob = d2h(&out_b, m * OUT_ROW);
            let pb = d2h(&pool_b, ROWS * IDX_ROW);
            let pool_diff = pa.iter().zip(&pb).filter(|(a, b)| a != b).count();
            let nonfinite = ob.iter().filter(|v| !v.is_finite()).count();
            let (mut e_ar, mut e_new, mut d_ar) = (0.0f64, 0.0f64, 0.0f64);
            let mut sel_diff = 0usize;
            for t in 0..m {
                if vrow_sel(&v, &hbt, pos, t) != sel_ar[t] {
                    sel_diff += 1;
                }
                let orc = oracle(&f, &hq[t * OUT_ROW..(t + 1) * OUT_ROW], &sel_ar[t]);
                let (ra, rb) = (&oa[t * OUT_ROW..(t + 1) * OUT_ROW], &ob[t * OUT_ROW..(t + 1) * OUT_ROW]);
                e_ar = e_ar.max(max_abs(ra, &orc));
                e_new = e_new.max(max_abs(rb, &orc));
                d_ar = d_ar.max(ra.iter().zip(rb).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max));
            }
            let tol = 10.0 * e_ar + 1e-7;
            println!("IDX-ATTN-VROW layer={layer} pos={pos} m={m} ar_vs_oracle={e_ar:.3e} vrow_vs_oracle={e_new:.3e} \
                      vrow_vs_ar={d_ar:.3e} tol={tol:.3e} sel_rows_differing={sel_diff} pool_bitdiff={pool_diff} \
                      nonfinite={nonfinite}");
            assert_eq!(nonfinite, 0, "layer {layer} pos {pos} m {m}: non-finite output");
            assert_eq!(sel_diff, 0, "layer {layer} pos {pos} m {m}: selected set differs from AR");
            assert_eq!(pool_diff, 0, "layer {layer} pos {pos} m {m}: index pool differs from AR");
            assert!(e_new <= tol, "layer {layer} pos {pos} m {m}: vrow error {e_new:.3e} > {tol:.3e} (AR {e_ar:.3e})");
            if e_ar > 0.0 {
                worst_ratio = worst_ratio.max(e_new / e_ar);
            }
            // R2R: a second call on the same input (pool reset) gives the same bits; tickets reset.
            let pool_c = upload(gpu, hist);
            assert_eq!(vrow_call(w, m, &x, &pool_c, &f, &fq, pos, &out_b, &v), 0);
            gpu.sync();
            assert_eq!(bits(&ob), bits(&d2h(&out_b, m * OUT_ROW)), "layer {layer} pos {pos} m {m}: R2R out differs");
            assert!(pb == d2h(&pool_c, ROWS * IDX_ROW), "layer {layer} pos {pos} m {m}: R2R pool differs");
            assert!(d2h(&v.ctr, v.nu).iter().all(|&c| c == 0), "layer {layer} pos {pos}: tickets not reset");
            n += 1;
        }
    }
    println!("*** PASS (qwen4moe idx_attn_vrow within 10x AR oracle error + 1e-7, same selection / pool as AR, R2R; \
              {n} cases, worst vrow/AR oracle-error ratio {worst_ratio:.2}) ***");
}

/// Row at absolute position `p` in every window (st, m) with st <= p < st + m, m = 1..8, later rows randomized (two
/// trials per window), first window of each m run twice (R2R): the output row must be bitwise identical everywhere.
/// The index pool is a consistent history: positions < st as written by m = 1 calls over p - 8 .. p + 7 with the
/// fixed per-position x, positions >= st as the fixture history (the window writes them itself).
fn m_invariance(f: &Fixture, w: &Layer, hist: &[u16], p: usize, v: &Vrow) -> (usize, usize) {
    let gpu = &f.gpu;
    let hbt = d2h(&f.bt, NB);
    let mut rng = Rng::new(4242 + p as u64);
    let px = (0..17 * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>();
    let pq = (0..17 * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>();
    let mm = IDX_ATTN_VROW_MAX;
    let x = gpu.alloc::<f32>(mm * HIDDEN).unwrap();
    let fq = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let out = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let pool = upload(gpu, hist);
    for q in p - 8..p + 8 {
        let i = q + 8 - p;
        x.copy_from_host(&px[i * HIDDEN..(i + 1) * HIDDEN]).unwrap();
        fq.copy_from_host(&pq[i * OUT_ROW..(i + 1) * OUT_ROW]).unwrap();
        assert_eq!(vrow_call(w, 1, &x, &pool, f, &fq, q, &out, v), 0, "history call pos {q}");
        gpu.sync();
    }
    let pool_h = d2h(&pool, ROWS * IDX_ROW);
    let (mut reference, mut calls, mut bad) = (None::<Vec<u32>>, 0usize, 0usize);
    for m in 1..=mm {
        for st in p + 1 - m..=p {
            let mut pl = pool_h.clone();
            for q in st..p + 8 {
                let r = phys(&hbt, q);
                pl[r * IDX_ROW..(r + 1) * IDX_ROW].copy_from_slice(&hist[r * IDX_ROW..(r + 1) * IDX_ROW]);
            }
            for trial in 0..2u64 {
                let mut rr = Rng::new(1000 + m as u64 * 31 + st as u64 * 7 + trial);
                let mut hx = vec![0f32; m * HIDDEN];
                let mut hq = vec![0f32; m * OUT_ROW];
                for t in 0..m {
                    let q = st + t;
                    for i in 0..HIDDEN {
                        hx[t * HIDDEN + i] = if q <= p { px[(q + 8 - p) * HIDDEN + i] } else { rr.normal() };
                    }
                    for i in 0..OUT_ROW {
                        hq[t * OUT_ROW + i] = if q <= p { pq[(q + 8 - p) * OUT_ROW + i] } else { 3.0 * rr.normal() };
                    }
                }
                x.copy_from_host(&hx).unwrap();
                fq.copy_from_host(&hq).unwrap();
                let reps = if trial == 0 && st == p + 1 - m { 2 } else { 1 };
                for _ in 0..reps {
                    pool.copy_from_host(&pl).unwrap();
                    assert_eq!(vrow_call(w, m, &x, &pool, f, &fq, st, &out, v), 0, "m {m} st {st}");
                    gpu.sync();
                    let o = d2h(&out, m * OUT_ROW);
                    let row: Vec<u32> = o[(p - st) * OUT_ROW..(p - st + 1) * OUT_ROW].iter().map(|v| v.to_bits()).collect();
                    match &reference {
                        None => reference = Some(row),
                        Some(r) => {
                            if *r != row {
                                bad += 1;
                                println!("  MISMATCH p {p} m {m} start {st} trial {trial}");
                            }
                        }
                    }
                    calls += 1;
                }
            }
        }
    }
    (calls, bad)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_vrow_row_m_invariant_and_r2r() {
    let f = fixture(&[3, 39]);
    let v = vrow_new(&f.gpu);
    // short rows (2600, 2601, 2603: every pos % 4), a page boundary (4099), rows straddling 8192 and long rows.
    let ps = [2600usize, 2601, 2603, 4099, 8190, 8193, 8200, 30001];
    let mut total = 0usize;
    for (layer, w, hist) in &f.layers {
        for &p in &ps {
            let (calls, bad) = m_invariance(&f, w, hist, p, &v);
            println!("IDX-ATTN-VROW-INV layer={layer} p={p} calls={calls} mismatches={bad}");
            assert_eq!(bad, 0, "layer {layer} p {p}: row output depends on m / window / other rows / run");
            total += calls;
        }
    }
    println!("*** PASS (qwen4moe idx_attn_vrow row m-invariant (m 1..8, all windows, random other rows) + R2R, \
              {total} calls) ***");
}
