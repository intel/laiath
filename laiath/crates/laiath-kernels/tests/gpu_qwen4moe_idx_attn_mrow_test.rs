// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! m-row MTP-verify indexer group + sparse FA (`laiath_qwen4moe_idx_attn_mrow`,
//! sycl/esimd_qwen4moe_idx_attn_mrow.cpp, S2 perf round 3 attention track) against the AR decode entry it must
//! equal row by row: `laiath_qwen4moe_idx_attn_decode` called at pos + t on x row t / fa_q row t, the m calls in
//! row order on the same pools. Checks per case, bit for bit: out [m, 16, 256] and the WHOLE index pool after the
//! call(s); then a second m-row call on the result is bit-identical (out and pool; R2R) with the arrival tickets
//! back at 0; -4 for m = 0 / 6, a short ld_s and pos + m > MAX_CTX. Real indexer weights of FA layers 3 and 39
//! (GGUF named by `LAIATH_Q4M_GGUF`), index-pool history pooled by the production kwrite over MAX_CTX = 32768
//! positions, K / V N(0,1) bf16, fa_q 3 * N(0,1), shuffled block table. Cases cover m = 2..5, every pos % 4 phase
//! inside the chunk (groups completed by rows of the same call), n_vis crossing top_g (identity -> rank select)
//! and LONG_NV (rank -> radix select inside one call), pos 0, and the last positions of MAX_CTX.
//! `qwen4moe_idx_attn_mrow_timing` prints the device-bound wall time per layer (100 back-to-back calls) of the
//! m-row call, of m AR calls, and of the prefill-shaped chain of fa_indexer_prefill steps (4)-(5) (the old verify).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_idx_attn_mrow_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::bf16w::laiath_bf16w_gemm_f32io;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_idx_kwrite_pool_m, laiath_qwen4exp_idx_q_prep_m, laiath_qwen4exp_idx_score_m,
    laiath_qwen4exp_idx_select_m, sel_stride, sparse_fa_scratch_floats,
};
use laiath_kernels::qwen4moe::{
    idx_attn_decode_scratch, idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_idx_attn_decode,
    laiath_qwen4moe_idx_attn_mrow, laiath_qwen4moe_sparse_fa_m, IDX_ATTN_MROW_MAX,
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
    let kp = upload(&gpu, &(0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>());
    let vp = upload(&gpu, &(0..ROWS * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>());
    let layers = layer_ids.iter().map(|&l| {
        let w = load_layer(&gpu, &gguf, l);
        let h = history_pool(&gpu, &w, &bt, 0x5EED_0000 + l as u64);
        (l, w, h)
    }).collect();
    Fixture { gpu, layers, bt, kp, vp }
}

#[allow(clippy::too_many_arguments)]
fn ar_call(w: &Layer, x: *const f32, pool: &DeviceBuffer<u16>, f: &Fixture, fa_q: *const f32, pos: usize,
           out: *mut f32, scr: &DeviceBuffer<f32>, ctr: &DeviceBuffer<u32>) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_decode(
            x, w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(), f.bt.as_ptr(), 0,
            NB as i32, PAGE as i32, fa_q, f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32, ROWS as i32, pos as i32,
            TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS, 1.0 / (HD as f32).sqrt(),
            out, scr.as_mut_ptr(), ctr.as_mut_ptr())
    }
}

#[allow(clippy::too_many_arguments)]
fn mrow_call(w: &Layer, m: usize, x: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, f: &Fixture,
             fa_q: &DeviceBuffer<f32>, pos: usize, out: &DeviceBuffer<f32>, scr: &DeviceBuffer<f32>, ld_s: usize,
             ctr: &DeviceBuffer<u32>) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_mrow(
            m as i32, x.as_ptr(), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
            f.bt.as_ptr(), 0, NB as i32, PAGE as i32, fa_q.as_ptr(), f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32,
            ROWS as i32, pos as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
            1.0 / (HD as f32).sqrt(), out.as_mut_ptr(), scr.as_mut_ptr(), ld_s as i32, ctr.as_mut_ptr())
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_mrow_matches_ar() {
    let f = fixture(&[3, 39]);
    let gpu = &f.gpu;
    let mut rng = Rng::new(0xA77E_2026);
    let (ar_f, ar_u) = idx_attn_decode_scratch(MAX_CTX);
    let ar_scr = gpu.alloc::<f32>(ar_f).unwrap();
    let ar_ctr = upload(gpu, &vec![0u32; ar_u]);
    let (mr_f, mr_u) = idx_attn_mrow_scratch(MAX_CTX);
    let ld_s = idx_attn_mrow_ld_s(MAX_CTX);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = upload(gpu, &vec![0u32; mr_u]);
    let mm = IDX_ATTN_MROW_MAX;
    let out_a = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let out_b = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // (pos, m): every pos % 4 phase, groups completed inside the call, n_vis crossing top_g (2048 + 4: 512 -> 513)
    // and LONG_NV (16383 + 4: 4096 -> 4097), pos 0, the tail of MAX_CTX.
    let cases: &[(usize, usize)] = &[
        (0, 2), (1, 5), (2046, 3), (2048, 5), (2751, 4), (8189, 3), (8190, 3), (8191, 2), (8192, 5),
        (16383, 5), (16385, 3), (30001, 4), (MAX_CTX - 5, 5),
    ];
    let mut n = 0usize;
    for (layer, w, hist) in &f.layers {
        for &(pos, m) in cases {
            let x = upload(gpu, &(0..m * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>());
            let fq = upload(gpu, &(0..m * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>());
            let pool_a = upload(gpu, hist);
            let pool_b = upload(gpu, hist);
            for t in 0..m {
                let rc = ar_call(w, unsafe { x.as_ptr().add(t * HIDDEN) }, &pool_a, &f,
                                 unsafe { fq.as_ptr().add(t * OUT_ROW) }, pos + t,
                                 unsafe { out_a.as_mut_ptr().add(t * OUT_ROW) }, &ar_scr, &ar_ctr);
                assert_eq!(rc, 0, "AR call layer {layer} pos {}", pos + t);
            }
            assert_eq!(mrow_call(w, m, &x, &pool_b, &f, &fq, pos, &out_b, &mr_scr, ld_s, &mr_ctr), 0,
                       "m-row call layer {layer} pos {pos} m {m}");
            gpu.sync();
            let oa = d2h(&out_a, m * OUT_ROW);
            let ob = d2h(&out_b, m * OUT_ROW);
            let pa = d2h(&pool_a, ROWS * IDX_ROW);
            let pb = d2h(&pool_b, ROWS * IDX_ROW);
            let out_diff = bits(&oa).iter().zip(bits(&ob)).filter(|(a, b)| **a != *b).count();
            let pool_diff = pa.iter().zip(&pb).filter(|(a, b)| a != b).count();
            let pool_written = pa.iter().zip(hist).filter(|(a, b)| a != b).count();
            assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0),
                    "layer {layer} pos {pos}: AR out degenerate");
            println!("IDX-ATTN-MROW layer={layer} pos={pos} m={m} out_bitdiff={out_diff} pool_bitdiff={pool_diff} \
                      pool_cells_written={pool_written}");
            assert_eq!(out_diff, 0, "layer {layer} pos {pos} m {m}: out differs from the AR calls");
            assert_eq!(pool_diff, 0, "layer {layer} pos {pos} m {m}: index pool differs from the AR calls");
            // R2R: the m-row call again on its own result (idempotent writes) gives the same bits; tickets reset.
            assert_eq!(mrow_call(w, m, &x, &pool_b, &f, &fq, pos, &out_b, &mr_scr, ld_s, &mr_ctr), 0);
            gpu.sync();
            assert_eq!(bits(&ob), bits(&d2h(&out_b, m * OUT_ROW)), "layer {layer} pos {pos}: second call out differs");
            assert!(pb == d2h(&pool_b, ROWS * IDX_ROW), "layer {layer} pos {pos}: second call pool differs");
            assert!(d2h(&mr_ctr, mr_u).iter().all(|&c| c == 0), "layer {layer} pos {pos}: tickets not reset");
            n += 1;
        }
    }
    // -4 contract.
    let (_, w, hist) = &f.layers[0];
    let x = upload(gpu, &vec![0.5f32; mm * HIDDEN]);
    let fq = upload(gpu, &vec![0.5f32; mm * OUT_ROW]);
    let pool = upload(gpu, hist);
    assert_eq!(mrow_call(w, 0, &x, &pool, &f, &fq, 100, &out_b, &mr_scr, ld_s, &mr_ctr), -4);
    assert_eq!(mrow_call(w, mm + 1, &x, &pool, &f, &fq, 100, &out_b, &mr_scr, ld_s, &mr_ctr), -4);
    assert_eq!(mrow_call(w, 3, &x, &pool, &f, &fq, 100, &out_b, &mr_scr, 64, &mr_ctr), -4);
    assert_eq!(mrow_call(w, 3, &x, &pool, &f, &fq, MAX_CTX - 2, &out_b, &mr_scr, ld_s, &mr_ctr), -4);
    println!("*** PASS (qwen4moe idx_attn_mrow == AR decode row by row, bit-exact, {n} cases, second call bit-exact) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_mrow_timing() {
    let f = fixture(&[3]);
    let gpu = &f.gpu;
    let (_, w, hist) = &f.layers[0];
    let mut rng = Rng::new(0x7133_2026);
    let (ar_f, ar_u) = idx_attn_decode_scratch(MAX_CTX);
    let ar_scr = gpu.alloc::<f32>(ar_f).unwrap();
    let ar_ctr = upload(gpu, &vec![0u32; ar_u]);
    let (mr_f, mr_u) = idx_attn_mrow_scratch(MAX_CTX);
    let ld_s = idx_attn_mrow_ld_s(MAX_CTX);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = upload(gpu, &vec![0u32; mr_u]);
    let mm = IDX_ATTN_MROW_MAX;
    let out = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    // chain scratch (fa_indexer_prefill steps (4)-(5))
    let q = gpu.alloc::<f32>(mm * QD).unwrap();
    let k_raw = gpu.alloc::<f32>(mm * KD).unwrap();
    let ld_c = MAX_CTX / 4;
    let scores = gpu.alloc::<f32>(mm * ld_c).unwrap();
    let ld_sel = sel_stride(TOP_G);
    let sel = gpu.alloc::<i32>(mm * ld_sel).unwrap();
    let (pa_n, pm_n) = sparse_fa_scratch_floats(mm, NH, TOP_G);
    let pa = gpu.alloc::<f32>(pa_n).unwrap();
    let pm = gpu.alloc::<f32>(pm_n).unwrap();
    let pool = upload(gpu, hist);
    const ITERS: usize = 100;
    for &pos in &[8190usize, 16000] {
        for m in 2..=mm {
            let x = upload(gpu, &(0..m * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>());
            let fq = upload(gpu, &(0..m * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>());
            let run = |label: &str, body: &mut dyn FnMut()| -> f64 {
                for _ in 0..5 { body(); }
                gpu.sync();
                let t0 = std::time::Instant::now();
                for _ in 0..ITERS { body(); }
                gpu.sync();
                let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
                println!("IDX-ATTN-MROW-TIME pos={pos} m={m} {label} us_per_layer={us:.1}");
                us
            };
            let t_mr = run("mrow", &mut || {
                assert_eq!(mrow_call(w, m, &x, &pool, &f, &fq, pos, &out, &mr_scr, ld_s, &mr_ctr), 0);
            });
            let t_ar = run("ar_x_m", &mut || {
                for t in 0..m {
                    assert_eq!(ar_call(w, unsafe { x.as_ptr().add(t * HIDDEN) }, &pool, &f,
                        unsafe { fq.as_ptr().add(t * OUT_ROW) }, pos + t, unsafe { out.as_mut_ptr().add(t * OUT_ROW) },
                        &ar_scr, &ar_ctr), 0);
                }
            });
            let t_ch = run("prefill_chain", &mut || unsafe {
                let (nb, pg, p0, mi) = (NB as i32, PAGE as i32, pos as i32, m as i32);
                assert_eq!(laiath_bf16w_gemm_f32io(w.iq.as_ptr(), x.as_ptr(), q.as_mut_ptr(), mi, QD as i32,
                    HIDDEN as i32, 256), 0);
                assert_eq!(laiath_bf16w_gemm_f32io(w.ik.as_ptr(), x.as_ptr(), k_raw.as_mut_ptr(), mi, KD as i32,
                    HIDDEN as i32, 256), 0);
                assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(pool.as_mut_ptr(), f.bt.as_ptr(), 0, nb, pg, p0, mi,
                    k_raw.as_ptr(), w.kn.as_ptr(), N_ROT, FREQ, EPS), 0);
                assert_eq!(laiath_qwen4exp_idx_q_prep_m(q.as_mut_ptr(), w.qn.as_ptr(), p0, mi, N_ROT, FREQ, EPS), 0);
                assert_eq!(laiath_qwen4exp_idx_score_m(q.as_ptr(), pool.as_ptr(), f.bt.as_ptr(), 0, nb, pg, p0, mi,
                    scores.as_mut_ptr(), ld_c as i32), 0);
                assert_eq!(laiath_qwen4exp_idx_select_m(scores.as_ptr(), ld_c as i32, p0, mi, TOP_G as i32,
                    sel.as_mut_ptr(), ld_sel as i32), 0);
                assert_eq!(laiath_qwen4moe_sparse_fa_m(fq.as_ptr(), f.kp.as_ptr(), f.vp.as_ptr(), f.bt.as_ptr(), 0, nb,
                    pg, KVS as i32, sel.as_ptr(), ld_sel as i32, p0, mi, TOP_G as i32, NH as i32, NKV as i32,
                    1.0 / (HD as f32).sqrt(), out.as_mut_ptr(), pa.as_mut_ptr(), pm.as_mut_ptr()), 0);
            });
            println!("IDX-ATTN-MROW-TIME pos={pos} m={m} SUMMARY mrow={t_mr:.1} ar_x_m={t_ar:.1} chain={t_ch:.1} \
                      saving_vs_chain_us={:.1} x10_layers_ms={:.3}", t_ch - t_mr, (t_ch - t_mr) * 10.0 / 1000.0);
        }
    }
}
