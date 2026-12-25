// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Schedule variant 2 of the m-row MTP-verify indexer group + sparse FA (`laiath_qwen4moe_idx_attn_mrow2`,
//! sycl/esimd_qwen4moe_idx_attn_mrow2.cpp, S2 perf round 4 fagdn track: L1 rows per thread and a split combine)
//! against the AR decode entry, bit for bit, for every schedule, on the fixture and cases of
//! gpu_qwen4moe_idx_attn_mrow_test.rs (real indexer weights of FA layers 3 and 39 from `LAIATH_Q4M_GGUF`).
//! `qwen4moe_idx_attn_mrow2_timing` prints the device-bound wall time per layer (200 back-to-back calls) of the
//! shipped m-row kernel and of every mrow2 schedule, interleaved, twice.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release
//!     --test gpu_qwen4moe_idx_attn_mrow2_test -- --ignored --nocapture --test-threads 1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::bf16w::laiath_bf16w_gemm_f32io;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::laiath_qwen4exp_idx_kwrite_pool_m;
use laiath_kernels::qwen4moe::{
    idx_attn_decode_scratch, idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_idx_attn_decode,
    laiath_qwen4moe_idx_attn_mrow, IDX_ATTN_MROW_MAX,
};
use laiath_kernels::qwen4moe_idx_attn_mrow2::laiath_qwen4moe_idx_attn_mrow2;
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


const SCHEDULES: &[(i32, i32)] = &[(2, 1), (2, 0), (4, 1), (4, 0), (8, 1), (8, 0)];

#[allow(clippy::too_many_arguments)]
fn mrow2_call(w: &Layer, m: usize, x: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, f: &Fixture,
              fa_q: &DeviceBuffer<f32>, pos: usize, out: &DeviceBuffer<f32>, scr: &DeviceBuffer<f32>, ld_s: usize,
              ctr: &DeviceBuffer<u32>, rpt: i32, split: i32) -> i32 {
    unsafe {
        laiath_qwen4moe_idx_attn_mrow2(
            m as i32, x.as_ptr(), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
            f.bt.as_ptr(), 0, NB as i32, PAGE as i32, fa_q.as_ptr(), f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32,
            ROWS as i32, pos as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
            1.0 / (HD as f32).sqrt(), out.as_mut_ptr(), scr.as_mut_ptr(), ld_s as i32, ctr.as_mut_ptr(), rpt, split)
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_mrow2_matches_ar() {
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
    // Same (pos, m) cases as qwen4moe_idx_attn_mrow_matches_ar.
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
            for t in 0..m {
                let rc = ar_call(w, unsafe { x.as_ptr().add(t * HIDDEN) }, &pool_a, &f,
                                 unsafe { fq.as_ptr().add(t * OUT_ROW) }, pos + t,
                                 unsafe { out_a.as_mut_ptr().add(t * OUT_ROW) }, &ar_scr, &ar_ctr);
                assert_eq!(rc, 0, "AR call layer {layer} pos {}", pos + t);
            }
            gpu.sync();
            let oa = d2h(&out_a, m * OUT_ROW);
            let pa = d2h(&pool_a, ROWS * IDX_ROW);
            assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0),
                    "layer {layer} pos {pos}: AR out degenerate");
            for &(rpt, split) in SCHEDULES {
                let pool_b = upload(gpu, hist);
                assert_eq!(mrow2_call(w, m, &x, &pool_b, &f, &fq, pos, &out_b, &mr_scr, ld_s, &mr_ctr, rpt, split), 0,
                           "m-row2 call layer {layer} pos {pos} m {m} rpt {rpt} split {split}");
                gpu.sync();
                let ob = d2h(&out_b, m * OUT_ROW);
                let pb = d2h(&pool_b, ROWS * IDX_ROW);
                let out_diff = bits(&oa).iter().zip(bits(&ob)).filter(|(a, b)| **a != *b).count();
                let pool_diff = pa.iter().zip(&pb).filter(|(a, b)| a != b).count();
                println!("IDX-ATTN-MROW2 layer={layer} pos={pos} m={m} rpt={rpt} split={split} out_bitdiff={out_diff} \
                          pool_bitdiff={pool_diff}");
                assert_eq!(out_diff, 0, "layer {layer} pos {pos} m {m} rpt {rpt} split {split}: out differs from AR");
                assert_eq!(pool_diff, 0, "layer {layer} pos {pos} m {m} rpt {rpt} split {split}: pool differs from AR");
                // Second call on its own result: same bits, tickets reset.
                assert_eq!(mrow2_call(w, m, &x, &pool_b, &f, &fq, pos, &out_b, &mr_scr, ld_s, &mr_ctr, rpt, split), 0);
                gpu.sync();
                assert_eq!(bits(&ob), bits(&d2h(&out_b, m * OUT_ROW)), "layer {layer} pos {pos}: second call out differs");
                assert!(pb == d2h(&pool_b, ROWS * IDX_ROW), "layer {layer} pos {pos}: second call pool differs");
                assert!(d2h(&mr_ctr, mr_u).iter().all(|&c| c == 0), "layer {layer} pos {pos}: tickets not reset");
                n += 1;
            }
        }
    }
    println!("*** PASS (qwen4moe idx_attn_mrow2 == AR decode row by row, bit-exact, {n} case x schedule runs) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_mrow2_timing() {
    let f = fixture(&[3]);
    let gpu = &f.gpu;
    let (_, w, hist) = &f.layers[0];
    let mut rng = Rng::new(0x7133_2026);
    let (mr_f, mr_u) = idx_attn_mrow_scratch(MAX_CTX);
    let ld_s = idx_attn_mrow_ld_s(MAX_CTX);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = upload(gpu, &vec![0u32; mr_u]);
    let mm = IDX_ATTN_MROW_MAX;
    let out = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let pool = upload(gpu, hist);
    const ITERS: usize = 200;
    for &pos in &[5269usize, 8190, 16000] {
        for m in 2..=mm {
            let x = upload(gpu, &(0..m * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>());
            let fq = upload(gpu, &(0..m * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>());
            let run = |label: &str, body: &mut dyn FnMut()| -> f64 {
                for _ in 0..10 { body(); }
                gpu.sync();
                let t0 = std::time::Instant::now();
                for _ in 0..ITERS { body(); }
                gpu.sync();
                let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
                println!("IDX-ATTN-MROW2-TIME pos={pos} m={m} {label} us_per_layer={us:.1}");
                us
            };
            // Interleave: mrow, then each schedule, twice.
            for rep in 0..2 {
                let t_mr = run(&format!("mrow rep{rep}"), &mut || {
                    assert_eq!(mrow_call(w, m, &x, &pool, &f, &fq, pos, &out, &mr_scr, ld_s, &mr_ctr), 0);
                });
                for &(rpt, split) in SCHEDULES {
                    let t2 = run(&format!("mrow2 rpt={rpt} split={split} rep{rep}"), &mut || {
                        assert_eq!(mrow2_call(w, m, &x, &pool, &f, &fq, pos, &out, &mr_scr, ld_s, &mr_ctr, rpt, split), 0);
                    });
                    println!("IDX-ATTN-MROW2-TIME pos={pos} m={m} SUMMARY rpt={rpt} split={split} mrow={t_mr:.1} \
                              mrow2={t2:.1} saving_us={:.1}", t_mr - t2);
                }
            }
        }
    }
}

/// K-M16: the DFlash2 verify width 6..8 runs the indexer as balanced row chunks of at most `IDX_ATTN_MROW_MAX` rows
/// in row order (forward/qwen4moe_attn.rs `idx_attn_mrow_rows`: 6 = 3 + 3, 7 = 4 + 3, 8 = 4 + 4) with the shipped
/// mrow2 schedule. The chained chunk calls must equal the m AR decode calls bit for bit (out rows and index pool).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_idx_attn_mrow2_chunked_m6_8_matches_ar() {
    use laiath_kernels::qwen4moe_idx_attn_mrow2::{IDX_MROW2_RPT, IDX_MROW2_SPLIT};
    let f = fixture(&[3, 39]);
    let gpu = &f.gpu;
    let mut rng = Rng::new(0xC4_0816);
    let (ar_f, ar_u) = idx_attn_decode_scratch(MAX_CTX);
    let ar_scr = gpu.alloc::<f32>(ar_f).unwrap();
    let ar_ctr = upload(gpu, &vec![0u32; ar_u]);
    let (mr_f, mr_u) = idx_attn_mrow_scratch(MAX_CTX);
    let ld_s = idx_attn_mrow_ld_s(MAX_CTX);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = upload(gpu, &vec![0u32; mr_u]);
    const M8: usize = 8;
    let out_a = gpu.alloc::<f32>(M8 * OUT_ROW).unwrap();
    let out_b = gpu.alloc::<f32>(M8 * OUT_ROW).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let cases: &[(usize, usize)] = &[
        (0, 8), (1, 6), (2044, 8), (2046, 7), (8188, 8), (8190, 6), (16380, 7), (30001, 8), (MAX_CTX - 8, 8),
    ];
    let mut n = 0usize;
    for (layer, w, hist) in &f.layers {
        for &(pos, m) in cases {
            let x = upload(gpu, &(0..m * HIDDEN).map(|_| rng.normal()).collect::<Vec<_>>());
            let fq = upload(gpu, &(0..m * OUT_ROW).map(|_| 3.0 * rng.normal()).collect::<Vec<_>>());
            let pool_a = upload(gpu, hist);
            for t in 0..m {
                let rc = ar_call(w, unsafe { x.as_ptr().add(t * HIDDEN) }, &pool_a, &f,
                                 unsafe { fq.as_ptr().add(t * OUT_ROW) }, pos + t,
                                 unsafe { out_a.as_mut_ptr().add(t * OUT_ROW) }, &ar_scr, &ar_ctr);
                assert_eq!(rc, 0, "AR call layer {layer} pos {}", pos + t);
            }
            gpu.sync();
            let oa = d2h(&out_a, m * OUT_ROW);
            let pa = d2h(&pool_a, ROWS * IDX_ROW);
            // The engine's chunking (balanced, at most IDX_ATTN_MROW_MAX rows, row order).
            let pool_b = upload(gpu, hist);
            let n_ch = m.div_ceil(IDX_ATTN_MROW_MAX);
            let (mut r0, mut sizes) = (0usize, Vec::new());
            for ci in 0..n_ch {
                let mc = m / n_ch + usize::from(ci < m % n_ch);
                let rc = unsafe {
                    laiath_qwen4moe_idx_attn_mrow2(
                        mc as i32, x.as_ptr().add(r0 * HIDDEN), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(),
                        w.kn.as_ptr(), pool_b.as_mut_ptr(), f.bt.as_ptr(), 0, NB as i32, PAGE as i32,
                        fq.as_ptr().add(r0 * OUT_ROW), f.kp.as_ptr(), f.vp.as_ptr(), KVS as i32, ROWS as i32,
                        (pos + r0) as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
                        1.0 / (HD as f32).sqrt(), out_b.as_mut_ptr().add(r0 * OUT_ROW), mr_scr.as_mut_ptr(),
                        ld_s as i32, mr_ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
                };
                assert_eq!(rc, 0, "chunk call layer {layer} pos {} rows {mc}", pos + r0);
                sizes.push(mc);
                r0 += mc;
            }
            gpu.sync();
            let ob = d2h(&out_b, m * OUT_ROW);
            let pb = d2h(&pool_b, ROWS * IDX_ROW);
            let out_diff = bits(&oa).iter().zip(bits(&ob)).filter(|(a, b)| **a != *b).count();
            let pool_diff = pa.iter().zip(&pb).filter(|(a, b)| a != b).count();
            println!("IDX-ATTN-MROW2-CHUNKED layer={layer} pos={pos} m={m} chunks={sizes:?} out_bitdiff={out_diff} \
                      pool_bitdiff={pool_diff}");
            assert_eq!(out_diff, 0, "layer {layer} pos {pos} m {m}: chunked out differs from AR");
            assert_eq!(pool_diff, 0, "layer {layer} pos {pos} m {m}: chunked pool differs from AR");
            assert!(d2h(&mr_ctr, mr_u).iter().all(|&c| c == 0), "layer {layer} pos {pos}: tickets not reset");
            n += 1;
        }
    }
    println!("*** PASS (qwen4moe idx_attn_mrow2 chunked m 6..8 == AR decode row by row, bit-exact, {n} cases) ***");
}
