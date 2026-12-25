// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode FA-layer indexer group + sparse FA (GQA 8) + combine in four launches
//! (`laiath_qwen4moe_idx_attn_decode`, sycl/esimd_qwen4moe_idx_attn_decode.cpp) against the 7-call chain it
//! replaces in forward/qwen4moe_attn.rs fa_indexer_decode steps (4)-(5) at m = 1:
//! laiath_bf16w_matvec_f32io_m (indexer q [512, 2048]) -> laiath_bf16w_matvec_f32io_m (indexer k [128, 2048])
//! -> laiath_qwen4exp_idx_kwrite_pool_m -> _idx_q_prep_m -> _idx_score_m -> _idx_select_m
//! -> laiath_qwen4moe_sparse_fa_gqa8_decode (16 q heads / 2 kv heads, head dim 256, page 64, top_g 512).
//!
//! Real indexer weights and norms of FA layers 3 and 39 of the GGUF named by `LAIATH_Q4M_GGUF` (first shard).
//! Index pool history: raw keys Wk . x_t (x_t ~ N(0,1), bf16 GEMM) for every position < MAX_CTX (262144, the
//! largest resident context of one B70 at --max-concurrent 1), pooled by the production kwrite (chunks of 4096
//! rows; the x blocks repeat with period 32768, the rope position does not); K / V N(0,1) bf16; fa_q 3 * N(0,1);
//! block table a random permutation of the pages. Cases: pos % 4 = 3, 0, 1, 2 at ctx 2752 (pos 2751..2754), pos 0,
//! 1000 and 2046 (n_vis <= top_g: every group selected), ctx 5312, the rank / radix select boundary (pos 16383:
//! n_vis 4096 rank, 16387: 4097 radix), pos 32766..32769 (below / at / above 32768), 65535..65538, 131071, 131072,
//! and the last four positions of MAX_CTX; plus two TIE cases (pooled keys of groups >= 256 zeroed, so fewer than
//! top_g scores are positive and the select must take the lowest-index groups of score 0) at pos 8195 (rank) and
//! 65539 (radix). Each case starts from the same history pool for both paths. Checks: fa_out within 1e-4 of max(|ref|, 1) of the chain; the whole index
//! pool: every row but row(pos) bit-identical to the pre-call pool, row(pos) raw half within one bf16 ulp of the
//! chain, the pooled half (pos % 4 == 3) no further from an f64 recompute from the cached raw keys than the chain's
//! plus one bf16 ulp of its maximum (rotated pairs can cancel, so ulp counts vs the chain are only printed), the
//! pooled half untouched when pos % 4 != 3; a second call bit-identical (pool and fa_out) with the arrival
//! tickets back at 0; the -4 argument contract. Control: the fused output at pos 2751 against the chain of
//! another x is far off (the selection is not vacuous).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_idx_attn_decode_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::bf16w::{laiath_bf16w_gemm_f32io, laiath_bf16w_matvec_f32io_m};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_idx_kwrite_pool_m, laiath_qwen4exp_idx_q_prep_m, laiath_qwen4exp_idx_score_m,
    laiath_qwen4exp_idx_select_m, sel_stride,
};
use laiath_kernels::qwen4moe::{
    idx_attn_decode_scratch, laiath_qwen4moe_idx_attn_decode, laiath_qwen4moe_sparse_fa_gqa8_decode,
    IDX_ATTN_DECODE_SCRATCH_FIXED_F32,
    sparse_fa_gqa8_decode_scratch,
};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const KVS: usize = NKV * HD;
const PAGE: usize = 64;
const TOP_G: usize = 512;
const MAX_CTX: usize = 262_144;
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

/// Distance in bf16 ulps of two finite bf16 values (sign-magnitude to ordered integers).
fn ulps(a: u16, b: u16) -> u32 {
    let ord = |v: u16| -> i32 { if v & 0x8000 != 0 { -((v & 0x7FFF) as i32) } else { v as i32 } };
    (ord(a) - ord(b)).unsigned_abs()
}

struct Layer {
    iq: DeviceBuffer<u16>,
    ik: DeviceBuffer<u16>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    kn_h: Vec<f32>,
}

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.indexer.{s}.weight");
    let kn_h = f32s(&read_tensor(gguf, &n("k_norm"), DT_F32, KD * 4));
    Layer {
        iq: upload(gpu, &u16s(&read_tensor(gguf, &n("q_proj"), DT_BF16, QD * HIDDEN * 2))),
        ik: upload(gpu, &u16s(&read_tensor(gguf, &n("k_proj"), DT_BF16, KD * HIDDEN * 2))),
        qn: upload(gpu, &f32s(&read_tensor(gguf, &n("q_norm"), DT_F32, KD * 4))),
        kn: upload(gpu, &kn_h),
        kn_h,
    }
}

fn bf2f(v: u16) -> f64 { f32::from_bits((v as u32) << 16) as f64 }

/// f64 pooled key of the group ending at row `r` (logical position p = 4g + 3) from the 4 cached bf16 raw keys of
/// `pool`: mean x0.25 -> RMSNorm (eps) * k_norm -> NEOX rope over dims [0, 64) at 4g, theta = f32(4g * inv_j) as
/// the kernels (inv_j = freq^(-2j/64) correctly rounded to f32; the kernels use the device sycl::pow value, <= 2 ulp
/// off), cos / sin in f64.
fn pooled_oracle(pool: &[u16], r: usize, p: usize, kn: &[f32]) -> Vec<f64> {
    let mut m = vec![0f64; KD];
    for d in 0..4 {
        let o = (r - 3 + d) * IDX_ROW;
        for (i, v) in m.iter_mut().enumerate() { *v += bf2f(pool[o + i]); }
    }
    for v in m.iter_mut() { *v *= 0.25; }
    let ss: f64 = m.iter().map(|v| v * v).sum::<f64>() / KD as f64;
    let rinv = 1.0 / (ss + EPS as f64).sqrt();
    let y: Vec<f64> = m.iter().zip(kn).map(|(v, k)| v * rinv * *k as f64).collect();
    let mut o = y.clone();
    let half = (N_ROT / 2) as usize;
    for j in 0..half {
        let inv = (FREQ as f64).powf(-2.0 * j as f64 / N_ROT as f64) as f32;
        let th = ((p - 3) as f32 * inv) as f64;
        let (sn, cs) = th.sin_cos();
        o[j] = y[j] * cs - y[j + half] * sn;
        o[j + half] = y[j] * sn + y[j + half] * cs;
    }
    o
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

/// The 7-call chain of fa_indexer_decode steps (4)-(5).
struct Chain {
    q: DeviceBuffer<f32>,
    k_raw: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    sel: DeviceBuffer<i32>,
    pa: DeviceBuffer<f32>,
    pm: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
}

impl Chain {
    fn new(gpu: &GpuDevice) -> Self {
        let (na, nm, nc) = sparse_fa_gqa8_decode_scratch(NH, NKV);
        Chain {
            q: gpu.alloc::<f32>(QD).unwrap(),
            k_raw: gpu.alloc::<f32>(KD).unwrap(),
            scores: gpu.alloc::<f32>(MAX_CTX / 4).unwrap(),
            sel: gpu.alloc::<i32>(sel_stride(TOP_G)).unwrap(),
            pa: gpu.alloc::<f32>(na).unwrap(),
            pm: gpu.alloc::<f32>(nm).unwrap(),
            ctr: upload(gpu, &vec![0u32; nc]),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn run(&self, w: &Layer, x: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, bt: &DeviceBuffer<i32>,
           fa_q: &DeviceBuffer<f32>, kp: &DeviceBuffer<u16>, vp: &DeviceBuffer<u16>, pos: usize,
           out: &DeviceBuffer<f32>) {
        let (nb, pg, p) = (NB as i32, PAGE as i32, pos as i32);
        unsafe {
            assert_eq!(laiath_bf16w_matvec_f32io_m(w.iq.as_ptr(), x.as_ptr(), self.q.as_mut_ptr(), 1, QD as i32, HIDDEN as i32), 0);
            assert_eq!(laiath_bf16w_matvec_f32io_m(w.ik.as_ptr(), x.as_ptr(), self.k_raw.as_mut_ptr(), 1, KD as i32, HIDDEN as i32), 0);
            assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(pool.as_mut_ptr(), bt.as_ptr(), 0, nb, pg, p, 1,
                self.k_raw.as_ptr(), w.kn.as_ptr(), N_ROT, FREQ, EPS), 0);
            assert_eq!(laiath_qwen4exp_idx_q_prep_m(self.q.as_mut_ptr(), w.qn.as_ptr(), p, 1, N_ROT, FREQ, EPS), 0);
            assert_eq!(laiath_qwen4exp_idx_score_m(self.q.as_ptr(), pool.as_ptr(), bt.as_ptr(), 0, nb, pg, p, 1,
                self.scores.as_mut_ptr(), (MAX_CTX / 4) as i32), 0);
            assert_eq!(laiath_qwen4exp_idx_select_m(self.scores.as_ptr(), (MAX_CTX / 4) as i32, p, 1, TOP_G as i32,
                self.sel.as_mut_ptr(), sel_stride(TOP_G) as i32), 0);
            assert_eq!(laiath_qwen4moe_sparse_fa_gqa8_decode(fa_q.as_ptr(), kp.as_ptr(), vp.as_ptr(), bt.as_ptr(), 0, nb,
                pg, KVS as i32, self.sel.as_ptr(), p, TOP_G as i32, NH as i32, NKV as i32, 1.0 / (HD as f32).sqrt(),
                out.as_mut_ptr(), self.pa.as_mut_ptr(), self.pm.as_mut_ptr(), self.ctr.as_mut_ptr()), 0);
        }
    }
}

/// Arguments of one fused call that the -4 checks vary.
#[derive(Clone, Copy)]
struct Args { pos: usize, page: i32, nh: i32, top_g: i32, hidden: i32, freq: f32, pool_rows: i32, x_off: usize }

impl Args {
    fn ok(pos: usize) -> Self {
        Args { pos, page: PAGE as i32, nh: NH as i32, top_g: TOP_G as i32, hidden: HIDDEN as i32, freq: FREQ,
               pool_rows: ROWS as i32, x_off: 0 }
    }
}

#[allow(clippy::too_many_arguments)]
fn fused(w: &Layer, x: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, bt: &DeviceBuffer<i32>, fa_q: &DeviceBuffer<f32>,
         kp: &DeviceBuffer<u16>, vp: &DeviceBuffer<u16>, out: &DeviceBuffer<f32>, scratch: &DeviceBuffer<f32>,
         ctr: &DeviceBuffer<u32>, a: Args) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_decode(
            x.as_ptr().add(a.x_off), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
            bt.as_ptr(), 0, NB as i32, a.page, fa_q.as_ptr(), kp.as_ptr(), vp.as_ptr(), KVS as i32, a.pool_rows,
            a.pos as i32, a.top_g, a.nh, NKV as i32, a.hidden, N_ROT, a.freq, EPS, 1.0 / (HD as f32).sqrt(),
            out.as_mut_ptr(), scratch.as_mut_ptr(), ctr.as_mut_ptr())
    }
}

fn open() -> (GgufFile, GpuDevice) {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    (GgufFile::open(&path).expect("open gguf"), GpuDevice::init().expect("GPU init"))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_decode_matches_chain() {
    let (gguf, gpu) = open();
    let mut rng = Rng::new(0x1DA7_2026);
    let mut bt: Vec<i32> = (0..NB as i32).collect();
    for i in (1..NB).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        bt.swap(i, j);
    }
    let d_bt = upload(&gpu, &bt);
    let row = |p: usize| (bt[p / PAGE] as usize) * PAGE + p % PAGE;
    let d_k = upload(&gpu, &(0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<u16>>());
    let d_v = upload(&gpu, &(0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<u16>>());
    let chain = Chain::new(&gpu);
    let (ns, nc) = idx_attn_decode_scratch(MAX_CTX);
    let d_scr = gpu.alloc::<f32>(ns).unwrap();
    let d_ctr = upload(&gpu, &vec![0u32; nc]);
    let d_pool_ref = gpu.alloc::<u16>(ROWS * IDX_ROW).unwrap();
    let d_pool_new = gpu.alloc::<u16>(ROWS * IDX_ROW).unwrap();
    let d_ref = gpu.alloc::<f32>(NH * HD).unwrap();
    let d_out = gpu.alloc::<f32>(NH * HD).unwrap();
    let d_x = gpu.alloc::<f32>(HIDDEN + 4).unwrap();
    let d_x2 = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_fq = gpu.alloc::<f32>(NH * HD).unwrap();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    for &layer in &[3usize, 39] {
        let w = load_layer(&gpu, &gguf, layer);
        let hist = history_pool(&gpu, &w, &d_bt, 0x5EED_0000 + layer as u64);
        // Tie history: pooled halves of the groups >= TIE_G zeroed (score exactly 0 there).
        const TIE_G: usize = 256;
        let mut hist_tie = hist.clone();
        for g in TIE_G..MAX_CTX / 4 {
            let o = row(4 * g + 3) * IDX_ROW;
            hist_tie[o + KD..o + IDX_ROW].fill(0);
        }
        let m = MAX_CTX;
        let cases: Vec<(usize, bool)> = [2751usize, 2752, 2753, 2754, 0, 1000, 2046, 5311, 16383, 16387, 32766, 32767,
            32768, 32769, 65535, 65536, 65537, 65538, 131071, 131072, m - 4, m - 3, m - 2, m - 1]
            .iter().map(|&p| (p, false)).chain([(8195usize, true), (65539, true)]).collect();
        for &(pos, tie) in &cases {
            let hist = if tie { &hist_tie } else { &hist };
            let x: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
            let fq: Vec<f32> = (0..NH * HD).map(|_| 3.0 * rng.normal()).collect();
            d_x.copy_from_host(&x).unwrap();
            d_fq.copy_from_host(&fq).unwrap();
            d_pool_ref.copy_from_host(&hist).unwrap();
            d_pool_new.copy_from_host(&hist).unwrap();
            chain.run(&w, &d_x, &d_pool_ref, &d_bt, &d_fq, &d_k, &d_v, pos, &d_ref);
            assert_eq!(fused(&w, &d_x, &d_pool_new, &d_bt, &d_fq, &d_k, &d_v, &d_out, &d_scr, &d_ctr, Args::ok(pos)), 0);
            gpu.sync();
            let want = d2h(&d_ref, NH * HD);
            let got = d2h(&d_out, NH * HD);
            let pref = d2h(&d_pool_ref, ROWS * IDX_ROW);
            let pnew = d2h(&d_pool_new, ROWS * IDX_ROW);
            let sc = d2h(&chain.scores, MAX_CTX / 4);

            // Second call on the same buffers: idempotent, bit-identical, tickets reset.
            assert_eq!(fused(&w, &d_x, &d_pool_new, &d_bt, &d_fq, &d_k, &d_v, &d_out, &d_scr, &d_ctr, Args::ok(pos)), 0);
            gpu.sync();
            assert_eq!(bits(&got), bits(&d2h(&d_out, NH * HD)), "layer {layer} pos {pos}: second call fa_out differs");
            assert!(pnew == d2h(&d_pool_new, ROWS * IDX_ROW), "layer {layer} pos {pos}: second call pool differs");
            let ctr = d2h(&d_ctr, nc);
            assert!(ctr.iter().all(|&c| c == 0), "layer {layer} pos {pos}: tickets not reset: {ctr:?}");

            // Index pool: only row(pos) changes; raw half (and pooled half at pos % 4 == 3) within 1 ulp of the chain.
            let r = row(pos);
            let (mut raw_ulp, mut pool_ulp) = (0u32, 0u32);
            let (mut pool_err, mut pool_err_ref, mut pool_max) = (0f64, 0f64, 0f64);
            for rr in 0..ROWS {
                let o = rr * IDX_ROW;
                if rr != r {
                    assert!(pnew[o..o + IDX_ROW] == hist[o..o + IDX_ROW], "layer {layer} pos {pos}: row {rr} written");
                    continue;
                }
                for i in 0..KD {
                    raw_ulp = raw_ulp.max(ulps(pnew[o + i], pref[o + i]));
                }
                for i in KD..IDX_ROW {
                    if pos % 4 == 3 {
                        pool_ulp = pool_ulp.max(ulps(pnew[o + i], pref[o + i]));
                    } else {
                        assert_eq!(pnew[o + i], hist[o + i], "layer {layer} pos {pos}: pooled half written at pos % 4 != 3");
                    }
                }
            }
            assert!(raw_ulp <= 1, "layer {layer} pos {pos}: raw key row {raw_ulp} ulps off the chain");
            if pos % 4 == 3 {
                // Pooled key: an element of a rotated pair can cancel, so compare absolute error against an f64
                // recompute from the cached raw keys (the fused one may not be worse than the chain's + 1 bf16 ulp
                // of the row maximum).
                let want64 = pooled_oracle(&pnew, r, pos, &w.kn_h);
                let want64_ref = pooled_oracle(&pref, r, pos, &w.kn_h);
                for i in 0..KD {
                    pool_max = pool_max.max(want64[i].abs());
                    pool_err = pool_err.max((bf2f(pnew[r * IDX_ROW + KD + i]) - want64[i]).abs());
                    pool_err_ref = pool_err_ref.max((bf2f(pref[r * IDX_ROW + KD + i]) - want64_ref[i]).abs());
                }
                assert!(pool_err <= pool_err_ref + pool_max / 128.0,
                    "layer {layer} pos {pos}: pooled key off f64 by {pool_err} (chain {pool_err_ref}, max {pool_max})");
                assert!(pref[r * IDX_ROW + KD..(r + 1) * IDX_ROW] != hist[r * IDX_ROW + KD..(r + 1) * IDX_ROW],
                    "layer {layer} pos {pos}: chain did not rewrite the pooled key (vacuous)");
            }

            let n_vis = (pos + 1) / 4;
            if tie {
                let pos_n = sc[..n_vis].iter().filter(|&&v| v > 0.0).count();
                println!("IDX-ATTN-DECODE layer={layer} pos={pos} tie case: {pos_n} positive of {n_vis} groups");
                assert!(n_vis > TOP_G && pos_n < TOP_G, "layer {layer} pos {pos}: tie case not tied ({pos_n})");
            }
            let mut s: Vec<f32> = sc[..n_vis].to_vec();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let margin = if n_vis > TOP_G { s[TOP_G - 1] - s[TOP_G] } else { f32::INFINITY };
            let mut max_abs = 0f32;
            let mut max_ref = 0f32;
            for (a, b) in got.iter().zip(&want) {
                assert!(a.is_finite(), "layer {layer} pos {pos}: non-finite fused output");
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(b.abs());
            }
            let n_sel = 4 * n_vis.min(TOP_G) + (pos + 1) % 4;
            println!("IDX-ATTN-DECODE layer={layer} pos={pos} tie={tie} n_sel={n_sel} sel_margin={margin:.3e} fa_out_max_abs={max_abs:.3e} \
                max_ref={max_ref:.3e} raw_ulp={raw_ulp} pooled_ulp_vs_chain={pool_ulp} pooled_f64_err={pool_err:.3e} \
                chain_pooled_f64_err={pool_err_ref:.3e} pooled_max={pool_max:.3e}");
            assert!(max_ref > 0.0, "layer {layer} pos {pos}: chain output all zero");
            // Indexer scores (end of the fused scratch) against the chain's: a q / pooled-key rope or score error
            // shows here before it flips the selection.
            let fsc = d2h(&d_scr, ns)[IDX_ATTN_DECODE_SCRATCH_FIXED_F32..IDX_ATTN_DECODE_SCRATCH_FIXED_F32 + n_vis].to_vec();
            let sc_max = sc[..n_vis].iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc_err = fsc.iter().zip(&sc[..n_vis]).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            println!("IDX-ATTN-DECODE layer={layer} pos={pos} score_max_abs_err={sc_err:.3e} score_max={sc_max:.3e}");
            assert!(sc_err <= 1e-5 * sc_max.max(1.0), "layer {layer} pos {pos}: scores off the chain by {sc_err}");
            assert!(max_abs <= 1e-4 * max_ref.max(1.0), "layer {layer} pos {pos}: fused differs from chain: {max_abs}");

            if pos == 2751 {
                // Control: the chain of another x (another selection) is far from this fused output.
                let x2: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
                d_x2.copy_from_host(&x2).unwrap();
                d_pool_ref.copy_from_host(&hist).unwrap();
                chain.run(&w, &d_x2, &d_pool_ref, &d_bt, &d_fq, &d_k, &d_v, pos, &d_ref);
                gpu.sync();
                let other = d2h(&d_ref, NH * HD);
                let d = got.iter().zip(&other).fold(0f32, |a, (p, q)| a.max((p - q).abs()));
                println!("IDX-ATTN-DECODE layer={layer} control other_x_max_abs={d:.3e}");
                assert!(d > 1e-2 * max_ref, "layer {layer}: control: another x gives the same output ({d})");
            }
        }

        // Bad arguments: -4, no launch.
        let bad = |a: Args| fused(&w, &d_x, &d_pool_new, &d_bt, &d_fq, &d_k, &d_v, &d_out, &d_scr, &d_ctr, a);
        let ok = Args::ok(2751);
        assert_eq!(bad(Args { page: 32, ..ok }), -4);
        assert_eq!(bad(Args { nh: 12, ..ok }), -4);
        assert_eq!(bad(Args { top_g: 513, ..ok }), -4);
        assert_eq!(bad(Args { top_g: 0, ..ok }), -4);
        assert_eq!(bad(Args { hidden: 2560, ..ok }), -4);
        assert_eq!(bad(Args { freq: 1.0e6, ..ok }), -4);
        assert_eq!(bad(Args { pool_rows: 0, ..ok }), -4);
        assert_eq!(bad(Args { pool_rows: 63, ..ok }), -4);
        assert_eq!(bad(Args { pos: MAX_CTX, ..ok }), -4);
        assert_eq!(bad(Args { x_off: 1, ..ok }), -4);
        gpu.sync();
        assert!(d2h(&d_ctr, nc).iter().all(|&c| c == 0));
    }
    println!("*** PASS (qwen4moe idx attn decode) ***");
}

#[path = "q4m_ia_common.rs"]
mod q4m_ia_common;
#[path = "q4m_common/q4m_golden_dev.rs"]
mod q4m_golden_dev;

/// FNV-1a 64 of `laiath_qwen4moe_idx_attn_decode`'s bytes on the KD-1b position tables (U1 positions incl. the
/// RT-103 mixed-path set; synthetic data of `q4m_ia_common`): per table the pools start from the same bytes, each
/// row is one m = 1 call of its session in row order; the hash runs over every row's `out` and then the whole
/// index pool after the table. Captured on the build before KD-1b (RT-106 pre-edit step, print mode); a decode
/// codegen change from the KD-1b refactor of the shared device bodies changes it.
/// Pre-edit capture: base 7fbf67c4a kernels, box laiath-ci-port (B70), log
/// `.laiath/tasks/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/scratch/kd1b/u4_preedit.log`.
/// Recaptured 2026-12-19 on a B70 box (driver libze-intel-gpu1 26.40.40196.15, IGC 2.42.14, icpx 2026.2.1)
/// from base 937711b (task 12-08-inkling-2-mini-enable-s3-perf, d-s3p-golden-gate-route); previous value 0x695c_3572_8ae6_fb2e
/// captured on box laiath-ci-port (q4m_golden_dev.rs:2).
const IA_DECODE_GOLDEN: u64 = 0x0de6_e796_4a95_1f0b;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_idx_attn_decode_golden_hash() {
    use q4m_ia_common as c;
    let gpu = GpuDevice::init().expect("GPU init");
    let d = c::ia_data();
    let (d_iq, d_ik, d_qn, d_kn) = (upload(&gpu, &d.iq), upload(&gpu, &d.ik), upload(&gpu, &d.qn), upload(&gpu, &d.kn));
    let (d_k, d_v) = (upload(&gpu, &d.k), upload(&gpu, &d.v));
    let d_pool = gpu.alloc::<u16>(c::POOL_ROWS * c::IDX_ROW).unwrap();
    let d_bts: Vec<DeviceBuffer<i32>> = d.bt.iter().map(|b| upload(&gpu, b)).collect();
    let (ns, nc) = idx_attn_decode_scratch(c::NB * c::PAGE);
    let d_scr = gpu.alloc::<f32>(ns).unwrap();
    let d_ctr = upload(&gpu, &vec![0u32; nc]);
    let d_out = gpu.alloc::<f32>(c::NH * c::HD).unwrap();
    let mut h = c::FNV0;
    for (ti, (name, pos)) in c::ia_tables().iter().enumerate() {
        let (x, fq) = c::ia_rows(ti, pos.len());
        let (d_x, d_fq) = (upload(&gpu, &x), upload(&gpu, &fq));
        d_pool.copy_from_host(&d.idx).unwrap();
        for (t, &p) in pos.iter().enumerate() {
            let rc = unsafe {
                laiath_qwen4moe_idx_attn_decode(
                    d_x.as_ptr().add(t * c::HIDDEN), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                    d_pool.as_mut_ptr(), d_bts[t].as_ptr(), 0, c::NB as i32, c::PAGE as i32,
                    d_fq.as_ptr().add(t * c::NH * c::HD), d_k.as_ptr(), d_v.as_ptr(), c::KVS as i32,
                    c::POOL_ROWS as i32, p as i32, c::TOP_G as i32, c::NH as i32, c::NKV as i32, c::HIDDEN as i32,
                    c::NROT, c::FREQ, c::EPS, c::SCALE, d_out.as_mut_ptr(), d_scr.as_mut_ptr(), d_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "{name} row {t} pos {p}: rc");
            let o = d2h(&d_out, c::NH * c::HD);
            assert!(o.iter().all(|v| v.is_finite()), "{name} row {t}: non-finite out");
            h = c::fnv_bytes(h, &o.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>());
        }
        let pool = d2h(&d_pool, c::POOL_ROWS * c::IDX_ROW);
        assert!(pool != d.idx, "{name}: pool unchanged");
        h = c::fnv_bytes(h, &pool.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        println!("IA-DECODE-GOLDEN table={name} pos={pos:?} running_hash={h:016x}");
    }
    assert!(d2h(&d_ctr, nc).iter().all(|&v| v == 0), "tickets not reset");
    println!("IA-DECODE-GOLDEN-HASH {h:016x}");
    if IA_DECODE_GOLDEN == 0 {
        panic!("print mode: IA_DECODE_GOLDEN not set; captured hash {h:016x}");
    }
    // The golden is B70 codegen (q4m_golden_dev): asserted on the capture device only.
    if !q4m_golden_dev::golden_on(&gpu, "IA-DECODE-GOLDEN", h, IA_DECODE_GOLDEN) {
        println!("*** PASS qwen4moe_idx_attn_decode_golden_hash (invariants only; golden not calibrated here) ***");
        return;
    }
    assert_eq!(h, IA_DECODE_GOLDEN, "decode bytes changed vs the pre-KD-1b build (RT-106)");
    println!("*** PASS qwen4moe_idx_attn_decode_golden_hash ***");
}
