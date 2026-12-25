// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode MoE block of an IQ4_XS layer in three launches (`laiath_qwen4moe_moe_iq4xs_decode`,
//! sycl/esimd_qwen4moe_moe_decode.cpp) against the 12-launch chain it replaces in forward/qwen4moe_moe.rs
//! `moe_iq4xs_rows` at m = 1: laiath_matvec_f32_batched (router) -> laiath_top_k_softmax_batched ->
//! laiath_moe_iq4xs_gate_up_swiglu_rows_f32 -> laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch ->
//! laiath_moe_weighted_sum_f32_m -> Q8_0 SOA shexp gate / up (aosparity) -> laiath_esimd_swiglu -> shexp down
//! -> laiath_matvec_f32_batched (shexp gate_inp) -> laiath_esimd_sigmoid -> laiath_scaled_add_ptr_m.
//!
//! Real weights of two IQ4_XS layers (0 and 5) of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), laid
//! out as the engine holds them (IQ4_XS raw rows, Q5_K SOA planes with legacy qh, Q8_0 SOA), three N(0,1)
//! inputs per layer. Checks: same top-8 set and weights, output within 1e-4 of max |ref|, a second call
//! bit-identical, the -4 argument contract. Control: the fused output of one input against the chain of
//! another input is far off (the comparison is not vacuous).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_decode_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch, laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd,
};
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_moe_iq4xs_gate_up_swiglu_rows_f32, laiath_qwen4moe_moe_iq4xs_decode, MOE_IQ4XS_DECODE_SHAPE,
};
use laiath_model::gguf::GgufFile;

// `GpuDevice` drop calls `laiath_gpu_shutdown()` unconditionally (process-global queue, no
// refcount): under the default parallel runner the first test to finish tears the queue down
// under the other. Serialize the GPU tests of this binary; the guard is taken before
// `GpuDevice::init` so the device drops first.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const IQ4_BLK: usize = 136;
const Q5_BLK: usize = 176;
const Q8_BLK: usize = 34;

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

/// Split fixed-size blocks into planes of the given (offset, width) fields.
fn planes(b: &[u8], blk: usize, fields: &[(usize, usize)]) -> Vec<Vec<u8>> {
    assert_eq!(b.len() % blk, 0);
    fields.iter().map(|&(o, w)| b.chunks_exact(blk).flat_map(|c| c[o..o + w].iter().copied()).collect()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// One layer on the device in the engine's layout.
struct Layer {
    router: DeviceBuffer<f32>,
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    down: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
    shg: Vec<DeviceBuffer<u8>>,  // scales, values
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let iqb = NEXP * FFN * (HIDDEN / 256) * IQ4_BLK;
    let q5b = NEXP * HIDDEN * (FFN / 256) * Q5_BLK;
    let q8g = FFN * (HIDDEN / 32) * Q8_BLK;
    let q8d = HIDDEN * (FFN / 32) * Q8_BLK;
    let up8 = |v: Vec<Vec<u8>>| v.iter().map(|p| upload(gpu, p)).collect::<Vec<_>>();
    let q8 = |b: Vec<u8>| up8(planes(&b, Q8_BLK, &[(0, 2), (2, 32)]));
    Layer {
        router: upload(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4))),
        gate: upload(gpu, &read_tensor(gguf, &n("ffn_gate_exps"), 23, iqb)),
        up: upload(gpu, &read_tensor(gguf, &n("ffn_up_exps"), 23, iqb)),
        down: up8(planes(&read_tensor(gguf, &n("ffn_down_exps"), 13, q5b), Q5_BLK,
                         &[(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)])),
        shg: q8(read_tensor(gguf, &n("ffn_gate_shexp"), 8, q8g)),
        shu: q8(read_tensor(gguf, &n("ffn_up_shexp"), 8, q8g)),
        shd: q8(read_tensor(gguf, &n("ffn_down_shexp"), 8, q8d)),
        gis: upload(gpu, &f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HIDDEN * 4))),
    }
}

/// Device scratch of the chain and of the fused call.
struct Scratch {
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down_out: DeviceBuffer<f32>,
    shg: DeviceBuffer<f32>,
    shu: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    shd: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
}

impl Scratch {
    fn new(gpu: &GpuDevice) -> Self {
        Scratch {
            logits: gpu.alloc(NEXP).unwrap(), idx: gpu.alloc(K).unwrap(), wgt: gpu.alloc(K).unwrap(),
            act: gpu.alloc(K * FFN).unwrap(), down_out: gpu.alloc(K * HIDDEN).unwrap(),
            shg: gpu.alloc(FFN).unwrap(), shu: gpu.alloc(FFN).unwrap(), sha: gpu.alloc(FFN).unwrap(),
            shd: gpu.alloc(HIDDEN).unwrap(), ssc: gpu.alloc(1).unwrap(),
        }
    }
}

/// The 12-launch chain of `moe_iq4xs_rows` at m = 1.
fn chain(w: &Layer, s: &Scratch, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) {
    let stride = (FFN * (HIDDEN / 256) * IQ4_BLK) as i64;
    unsafe {
        assert_eq!(ew::laiath_matvec_f32_batched(w.router.as_ptr(), x.as_ptr(), s.logits.as_mut_ptr(), 1, NEXP as i32, HIDDEN as i32), 0);
        assert_eq!(ew::laiath_top_k_softmax_batched(s.logits.as_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), 1, NEXP as i32, K as i32), 0);
        assert_eq!(laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
            w.gate.as_ptr(), w.up.as_ptr(), stride, x.as_ptr(), s.idx.as_ptr(), s.act.as_mut_ptr(),
            K as i32, FFN as i32, HIDDEN as i32, K as i32, NEXP as i32), 0);
        assert_eq!(laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
            w.down[0].as_ptr(), w.down[1].as_ptr(), w.down[2].as_ptr(), w.down[3].as_ptr(), w.down[4].as_ptr(),
            s.idx.as_ptr(), s.act.as_ptr(), s.down_out.as_mut_ptr(), HIDDEN as i32, FFN as i32, K as i32), 0);
        assert_eq!(ew::laiath_moe_weighted_sum_f32_m(
            s.down_out.as_ptr(), s.wgt.as_ptr(), std::ptr::null(), out.as_mut_ptr(), std::ptr::null_mut(),
            1, K as i32, HIDDEN as i32), 0);
        assert_eq!(laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
            w.shg[0].as_ptr(), w.shg[1].as_ptr(), x.as_ptr(), s.shg.as_mut_ptr(), FFN as i32, HIDDEN as i32), 0);
        assert_eq!(laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
            w.shu[0].as_ptr(), w.shu[1].as_ptr(), x.as_ptr(), s.shu.as_mut_ptr(), FFN as i32, HIDDEN as i32), 0);
        assert_eq!(ew::laiath_esimd_swiglu(s.shg.as_ptr(), s.shu.as_ptr(), s.sha.as_mut_ptr(), FFN as i32), 0);
        assert_eq!(laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
            w.shd[0].as_ptr(), w.shd[1].as_ptr(), s.sha.as_ptr(), s.shd.as_mut_ptr(), HIDDEN as i32, FFN as i32), 0);
        assert_eq!(ew::laiath_matvec_f32_batched(w.gis.as_ptr(), x.as_ptr(), s.ssc.as_mut_ptr(), 1, 1, HIDDEN as i32), 0);
        assert_eq!(ew::laiath_esimd_sigmoid(s.ssc.as_ptr(), s.ssc.as_mut_ptr(), 1), 0);
        assert_eq!(ew::laiath_scaled_add_ptr_m(out.as_mut_ptr(), s.shd.as_ptr(), s.ssc.as_ptr(), 1, HIDDEN as i32), 0);
    }
}

/// The fused call; `x` / `out` are raw pointers so the -4 checks can pass misaligned ones.
fn fused(w: &Layer, s: &Scratch, x: *const f32, out: *mut f32, shape: (usize, usize, usize, usize)) -> i32 {
    let (hidden, ffn, n_experts, k) = shape;
    unsafe {
        laiath_qwen4moe_moe_iq4xs_decode(
            x, w.router.as_ptr(), w.gate.as_ptr(), w.up.as_ptr(),
            w.down[0].as_ptr() as *const u16, w.down[1].as_ptr() as *const u16, w.down[2].as_ptr(),
            w.down[3].as_ptr(), w.down[4].as_ptr(),
            w.shg[0].as_ptr() as *const u16, w.shg[1].as_ptr() as *const i8,
            w.shu[0].as_ptr() as *const u16, w.shu[1].as_ptr() as *const i8,
            w.shd[0].as_ptr() as *const u16, w.shd[1].as_ptr() as *const i8, w.gis.as_ptr(),
            out, s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), hidden as i32, ffn as i32, n_experts as i32, k as i32)
    }
}

fn sorted_route(idx: &[i32], wgt: &[f32]) -> Vec<(i32, f32)> {
    let mut v: Vec<(i32, f32)> = idx.iter().copied().zip(wgt.iter().copied()).collect();
    v.sort_by_key(|p| p.0);
    v
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_iq4xs_decode_matches_chain() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MOE_IQ4XS_DECODE_SHAPE, (HIDDEN, FFN, NEXP, K));
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let s_ref = Scratch::new(&gpu);
    let s_new = Scratch::new(&gpu);
    let d_ref = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_out = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_x = gpu.alloc::<f32>(HIDDEN + 4).unwrap();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    for &layer in &[0usize, 5] {
        let w = load_layer(&gpu, &gguf, layer);
        let mut first: Option<(Vec<f32>, Vec<f32>)> = None; // (fused out, chain out) of input 0
        for (n, seed) in [0x51_2026u64, 0x52_2026, 0x53_2026].into_iter().enumerate() {
            let mut rng = Rng::new(seed + layer as u64);
            let x: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
            d_x.copy_from_host(&x).unwrap();
            chain(&w, &s_ref, &d_x, &d_ref);
            assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
            gpu.sync();
            let want = d2h(&d_ref, HIDDEN);
            let got = d2h(&d_out, HIDDEN);
            let (ri, rw) = (d2h(&s_ref.idx, K), d2h(&s_ref.wgt, K));
            let (ni, nw) = (d2h(&s_new.idx, K), d2h(&s_new.wgt, K));
            let (rr, nr) = (sorted_route(&ri, &rw), sorted_route(&ni, &nw));
            assert_eq!(rr.iter().map(|p| p.0).collect::<Vec<_>>(), nr.iter().map(|p| p.0).collect::<Vec<_>>(),
                "layer {layer} input {n}: top-8 set differs: chain {ri:?} fused {ni:?}");
            for (a, b) in rr.iter().zip(&nr) {
                assert!((a.1 - b.1).abs() <= 1e-5, "layer {layer} input {n}: expert {} weight {} vs {}", a.0, a.1, b.1);
            }
            assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
            gpu.sync();
            let again = d2h(&d_out, HIDDEN);
            assert_eq!(bits(&got), bits(&again), "layer {layer} input {n}: second fused call not bit-identical");
            let max_ref = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let mut max_abs = 0f32;
            for (a, b) in got.iter().zip(&want) {
                assert!(a.is_finite(), "layer {layer} input {n}: non-finite fused output");
                max_abs = max_abs.max((a - b).abs());
            }
            println!("MOE-DECODE layer={layer} input={n} top8={ni:?} max_abs={max_abs:e} max_ref={max_ref:e}");
            assert!(max_ref > 0.0, "layer {layer} input {n}: chain output is all zero");
            assert!(max_abs <= 1e-4 * max_ref, "layer {layer} input {n}: fused differs from chain: max_abs {max_abs} max_ref {max_ref}");
            if n == 0 {
                first = Some((got, want));
            } else if n == 1 {
                // Control: input 0's fused output against input 1's chain output is far off.
                let (f0, _) = first.as_ref().unwrap();
                let d = f0.iter().zip(&want).fold(0f32, |a, (p, q)| a.max((p - q).abs()));
                assert!(d > 1e-2 * max_ref, "layer {layer}: control: another input gives the same output ({d})");
            }
        }

        // Bad arguments: -4, no launch.
        let shp = MOE_IQ4XS_DECODE_SHAPE;
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, shp.1, shp.2, 4)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (1024, shp.1, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, 768, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, shp.1, 128, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, unsafe { d_x.as_ptr().add(1) }, d_out.as_mut_ptr(), shp), -4);
        assert_eq!(fused(&w, &s_new, std::ptr::null(), d_out.as_mut_ptr(), shp), -4);
    }
    println!("*** PASS (qwen4moe moe iq4xs decode) ***");
}

// ---------------------------------------------------------------------------------------------------------
// Stress: all 8 IQ4_XS layers, NIN fused calls queued back to back (no host sync between them), each against
// the chain and an f64 host oracle that dequantizes the raw GGUF blocks of the 8 selected experts. Oracle
// routing = top-8 of the fused kernel's own f32 logits (ties -> lowest index); those logits must lie within
// 1e-4 (relative) of the f64 logits. Plus exact ties (router row of rank r+1 := row of rank r, at the 8/9
// boundary and at the top) and a NaN input (every expert id in range, no device fault).
// ---------------------------------------------------------------------------------------------------------

const IQ4_KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn h2f(b: &[u8]) -> f64 { half::f16::from_le_bytes([b[0], b[1]]).to_f64() }

/// IQ4_XS row (HIDDEN values) of expert `e`, row `i`.
fn iq4_row(raw: &[u8], e: usize, i: usize) -> Vec<f64> {
    let rb = (HIDDEN / 256) * IQ4_BLK;
    let row = &raw[e * FFN * rb + i * rb..][..rb];
    let mut y = vec![0f64; HIDDEN];
    for s in 0..HIDDEN / 256 {
        let b = &row[s * IQ4_BLK..][..IQ4_BLK];
        let d = h2f(&b[0..2]);
        let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
        for ib in 0..8 {
            let sl = b[4 + ib / 2] as u32;
            let ls = ((sl >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let q = b[8 + ib * 16 + j];
                y[s * 256 + ib * 32 + j] = dl * IQ4_KV[(q & 0xf) as usize] as f64;
                y[s * 256 + ib * 32 + j + 16] = dl * IQ4_KV[(q >> 4) as usize] as f64;
            }
        }
    }
    y
}

/// Q5_K row (FFN values) of expert `e`, output row `i`, from raw AOS blocks.
fn q5k_row(raw: &[u8], e: usize, i: usize) -> Vec<f64> {
    let nb = FFN / 256;
    let mut y = vec![0f64; FFN];
    for b5 in 0..nb {
        let b = &raw[((e * HIDDEN + i) * nb + b5) * Q5_BLK..][..Q5_BLK];
        let (d, dmin) = (h2f(&b[0..2]), h2f(&b[2..4]));
        let sc = &b[4..16];
        let (qh, qs) = (&b[16..48], &b[48..176]);
        let scale_min = |j: usize| -> (f64, f64) {
            if j < 4 {
                ((sc[j] & 63) as f64, (sc[j + 4] & 63) as f64)
            } else {
                (((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4)) as f64, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f64)
            }
        };
        for c in 0..4 {
            let (s1, m1) = scale_min(2 * c);
            let (s2, m2) = scale_min(2 * c + 1);
            for l in 0..32 {
                let lo = (qs[c * 32 + l] & 0xf) as u32 + if qh[l] & (1 << (2 * c)) != 0 { 16 } else { 0 };
                let hi = (qs[c * 32 + l] >> 4) as u32 + if qh[l] & (2 << (2 * c)) != 0 { 16 } else { 0 };
                y[b5 * 256 + c * 64 + l] = d * s1 * lo as f64 - dmin * m1;
                y[b5 * 256 + c * 64 + 32 + l] = d * s2 * hi as f64 - dmin * m2;
            }
        }
    }
    y
}

/// Q8_0 row (`cols` values) `i` from raw AOS blocks.
fn q8_row(raw: &[u8], i: usize, cols: usize) -> Vec<f64> {
    let nb = cols / 32;
    let mut y = vec![0f64; cols];
    for b8 in 0..nb {
        let b = &raw[(i * nb + b8) * Q8_BLK..][..Q8_BLK];
        let d = h2f(&b[0..2]);
        for j in 0..32 {
            y[b8 * 32 + j] = d * (b[2 + j] as i8) as f64;
        }
    }
    y
}

fn dot64(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(p, q)| p * q).sum() }
fn f64v(v: &[f32]) -> Vec<f64> { v.iter().map(|&x| x as f64).collect() }
fn silu64(v: f64) -> f64 { v / (1.0 + (-v).exp()) }

/// Top-8 of `l`, larger first, ties -> lowest index.
fn top8(l: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..l.len()).collect();
    o.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
    o.truncate(K);
    o
}

struct Host {
    router: Vec<f32>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    shg: Vec<u8>,
    shu: Vec<u8>,
    shd: Vec<u8>,
    gis: Vec<f32>,
}

fn load_host(gguf: &GgufFile, l: usize) -> Host {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let iqb = NEXP * FFN * (HIDDEN / 256) * IQ4_BLK;
    Host {
        router: f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4)),
        gate: read_tensor(gguf, &n("ffn_gate_exps"), 23, iqb),
        up: read_tensor(gguf, &n("ffn_up_exps"), 23, iqb),
        down: read_tensor(gguf, &n("ffn_down_exps"), 13, NEXP * HIDDEN * (FFN / 256) * Q5_BLK),
        shg: read_tensor(gguf, &n("ffn_gate_shexp"), 8, FFN * (HIDDEN / 32) * Q8_BLK),
        shu: read_tensor(gguf, &n("ffn_up_shexp"), 8, FFN * (HIDDEN / 32) * Q8_BLK),
        shd: read_tensor(gguf, &n("ffn_down_shexp"), 8, HIDDEN * (FFN / 32) * Q8_BLK),
        gis: f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HIDDEN * 4)),
    }
}

/// f64 oracle of the block for input `x` on routing `sel` (softmax over the f64 logits of `sel`).
fn oracle(h: &Host, router: &[f32], x: &[f32], sel: &[usize]) -> Vec<f64> {
    let xd = f64v(x);
    let lg: Vec<f64> = sel.iter().map(|&e| dot64(&f64v(&router[e * HIDDEN..][..HIDDEN]), &xd)).collect();
    let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = lg.iter().map(|v| (v - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let mut out = vec![0f64; HIDDEN];
    for (j, &e) in sel.iter().enumerate() {
        let act: Vec<f64> = (0..FFN)
            .map(|i| silu64(dot64(&iq4_row(&h.gate, e, i), &xd)) * dot64(&iq4_row(&h.up, e, i), &xd))
            .collect();
        let w = ex[j] / sum;
        for (i, o) in out.iter_mut().enumerate() {
            *o += w * dot64(&q5k_row(&h.down, e, i), &act);
        }
    }
    let sha: Vec<f64> = (0..FFN)
        .map(|i| silu64(dot64(&q8_row(&h.shg, i, HIDDEN), &xd)) * dot64(&q8_row(&h.shu, i, HIDDEN), &xd))
        .collect();
    let g = 1.0 / (1.0 + (-dot64(&f64v(&h.gis), &xd)).exp());
    for (i, o) in out.iter_mut().enumerate() {
        *o += g * dot64(&q8_row(&h.shd, i, FFN), &sha);
    }
    out
}

/// (max |got - want|, max |want|).
fn err64(got: &[f32], want: &[f64]) -> (f64, f64) {
    let mr = want.iter().fold(0f64, |a, v| a.max(v.abs()));
    let ma = got.iter().zip(want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    (ma, mr)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_iq4xs_decode_stress_oracle() {
    const NIN: usize = 6;
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let s_ref = Scratch::new(&gpu);
    let s_new = Scratch::new(&gpu);
    let d_tmp = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_outs: Vec<DeviceBuffer<f32>> = (0..NIN).map(|_| gpu.alloc::<f32>(HIDDEN).unwrap()).collect();
    let d_xs: Vec<DeviceBuffer<f32>> = (0..NIN).map(|_| gpu.alloc::<f32>(HIDDEN).unwrap()).collect();
    let (mut worst_fused, mut worst_chain) = (0f64, 0f64);
    for layer in 0..8usize {
        let h = load_host(&gguf, layer);
        let w = load_layer(&gpu, &gguf, layer);
        let xs: Vec<Vec<f32>> = (0..NIN)
            .map(|n| {
                let mut rng = Rng::new(0x5_7E55 + (layer * 16 + n) as u64);
                let sc = [1.0f32, 0.05, 8.0, 1.0, 0.5, 2.0][n];
                (0..HIDDEN).map(|_| sc * rng.normal()).collect()
            })
            .collect();
        for n in 0..NIN {
            d_xs[n].copy_from_host(&xs[n]).unwrap();
        }
        // NIN fused calls queued with no host sync in between (scratch reused across them).
        for n in 0..NIN {
            assert_eq!(fused(&w, &s_new, d_xs[n].as_ptr(), d_outs[n].as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
        }
        gpu.sync();
        let outs: Vec<Vec<f32>> = d_outs.iter().map(|b| d2h(b, HIDDEN)).collect();
        for n in 0..NIN {
            assert_eq!(fused(&w, &s_new, d_xs[n].as_ptr(), d_tmp.as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
            gpu.sync();
            let again = d2h(&d_tmp, HIDDEN);
            assert!(again.iter().zip(&outs[n]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "layer {layer} input {n}: queued vs single call not bit-identical");
            let lg = d2h(&s_new.logits, NEXP);
            let ni: Vec<usize> = d2h(&s_new.idx, K).iter().map(|&v| v as usize).collect();
            let sel = top8(&lg);
            assert_eq!(ni, sel, "layer {layer} input {n}: fused idx != lowest-index top-8 of its own logits");
            let xd = f64v(&xs[n]);
            let lerr = (0..NEXP).fold(0f64, |a, e| {
                let l64 = dot64(&f64v(&h.router[e * HIDDEN..][..HIDDEN]), &xd);
                a.max((l64 - lg[e] as f64).abs() / (1.0 + l64.abs()))
            });
            assert!(lerr < 1e-4, "layer {layer} input {n}: fused logits off f64 by {lerr}");
            let want = oracle(&h, &h.router, &xs[n], &sel);
            chain(&w, &s_ref, &d_xs[n], &d_tmp);
            gpu.sync();
            let ch = d2h(&d_tmp, HIDDEN);
            let (fa, mr) = err64(&outs[n], &want);
            let (ca, _) = err64(&ch, &want);
            println!("MOE-STRESS layer={layer} input={n} fused_vs_f64={:.3e} chain_vs_f64={:.3e} max_ref={mr:.3e} logit_err={lerr:.1e} top8={ni:?}",
                fa / mr, ca / mr);
            worst_fused = worst_fused.max(fa / mr);
            worst_chain = worst_chain.max(ca / mr);
            assert!(fa <= 1e-3 * mr, "layer {layer} input {n}: fused off the f64 oracle: {fa} vs max {mr}");
        }

        // Exact ties: router row of rank r+1 := row of rank r (identical rows give identical f32 logits).
        if layer == 0 || layer == 7 {
            let lg = d2h(&s_new.logits, NEXP); // logits of the last input
            let x = &xs[NIN - 1];
            let mut ord: Vec<usize> = (0..NEXP).collect();
            ord.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
            for (ra, rb) in [(7usize, 8usize), (0, 1)] {
                let (p, q) = (ord[ra], ord[rb]);
                let mut r2 = h.router.clone();
                let src = r2[p * HIDDEN..][..HIDDEN].to_vec();
                r2[q * HIDDEN..][..HIDDEN].copy_from_slice(&src);
                w.router.copy_from_host(&r2).unwrap();
                assert_eq!(fused(&w, &s_new, d_xs[NIN - 1].as_ptr(), d_tmp.as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
                gpu.sync();
                let got = d2h(&d_tmp, HIDDEN);
                let lg2 = d2h(&s_new.logits, NEXP);
                assert_eq!(lg2[p].to_bits(), lg2[q].to_bits(), "tie setup: logits of {p} and {q} differ");
                let ni: Vec<usize> = d2h(&s_new.idx, K).iter().map(|&v| v as usize).collect();
                let sel = top8(&lg2);
                assert_eq!(ni, sel, "layer {layer} tie {p}/{q}: fused idx {ni:?} != lowest-index top-8 {sel:?}");
                let want = oracle(&h, &r2, x, &sel);
                let (fa, mr) = err64(&got, &want);
                chain(&w, &s_ref, &d_xs[NIN - 1], &d_tmp);
                gpu.sync();
                let ci = d2h(&s_ref.idx, K);
                println!("MOE-TIE layer={layer} ranks={ra}/{rb} experts={p}/{q} fused_idx={ni:?} chain_idx={ci:?} fused_vs_f64={:.3e}", fa / mr);
                assert!(fa <= 1e-3 * mr, "layer {layer} tie: fused off the f64 oracle: {fa} vs {mr}");
            }
            w.router.copy_from_host(&h.router).unwrap();
        }

        // NaN input: rc 0, every expert id in range, no device fault.
        if layer == 0 {
            d_tmp.copy_from_host(&vec![f32::NAN; HIDDEN]).unwrap();
            assert_eq!(fused(&w, &s_new, d_tmp.as_ptr(), d_outs[0].as_mut_ptr(), MOE_IQ4XS_DECODE_SHAPE), 0);
            gpu.sync();
            let ni = d2h(&s_new.idx, K);
            println!("MOE-NAN idx={ni:?}");
            assert!(ni.iter().all(|&v| (0..NEXP as i32).contains(&v)), "NaN input: expert id out of range {ni:?}");
        }
    }
    println!("MOE-STRESS worst fused_vs_f64={worst_fused:.3e} chain_vs_f64={worst_chain:.3e}");
    println!("*** PASS (qwen4moe moe iq4xs decode stress oracle) ***");
}
