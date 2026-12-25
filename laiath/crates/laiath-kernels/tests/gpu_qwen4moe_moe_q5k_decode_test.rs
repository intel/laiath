// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) in three
//! launches (`laiath_qwen4moe_moe_q5k_decode`, sycl/esimd_qwen4moe_moe_q5k_decode.cpp) against the K-quant chain it
//! replaces in forward/qwen4moe_moe.rs `moe_kquant` at m = 1 (layers/moe_qwen.rs seq_len 1 arm):
//! laiath_esimd_f32_to_bf16_copy (x) -> laiath_esimd_matvec_bf16 (gate_inp_bf16 router) -> laiath_top_k_softmax
//! -> laiath_moe_fused (laiath_moe_fused_int4: Q5_K SOA gate/up, Q6_K SOA down, Q8_0 SOA shexp, bf16 I/O)
//! -> laiath_esimd_bf16_to_f32_copy, plus an f64 host oracle that dequantizes the raw GGUF blocks.
//!
//! Real weights of Q5_K layers of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), laid out as the engine
//! holds them (bf16 router from laiath_esimd_f32_to_bf16_copy, Q5_K SOA planes with legacy qh, Q6_K SOA planes
//! ql / qh / scales / d, Q8_0 SOA).
//!
//! `qwen4moe_moe_q5k_decode_matches_chain`: layers 34 and 38, three N(0,1) inputs each. Same top-8 set and
//! weights as the chain, output within 1e-2 of max |ref| of the chain (the chain rounds the routed sum and the
//! output to bf16), within 1e-3 of max |ref| of the f64 oracle (the chain's own f64 error is printed), a second
//! call bit-identical, the -4 argument contract. Control: the fused output of one input against the chain of
//! another input is far off (the comparison is not vacuous).
//!
//! `qwen4moe_moe_q5k_decode_stress_oracle`: layers 32, 36, 39, six inputs of scales 0.05..8 queued with no host
//! sync, each bit-identical to a single call, routed by the lowest-index top-8 of its own logits (which lie
//! within 1e-4 of f64), within 1e-3 of the f64 oracle; exact router ties (rank 7/8 and 0/1) and a NaN input
//! (every expert id in range, no device fault, the arrival ticket reset for the next call).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_q5k_decode_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_q5k_decode, MOE_Q5K_DECODE_SHAPE};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const Q5_BLK: usize = 176;
const Q6_BLK: usize = 210;
const Q8_BLK: usize = 34;
const DT_Q5_K: u32 = 13;
const DT_Q6_K: u32 = 14;
const DT_Q8_0: u32 = 8;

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

/// RNE f32 -> bf16 -> f32 (as laiath_esimd_f32_to_bf16_copy, no NaN here).
fn bf16r(v: f32) -> f32 {
    let u = v.to_bits();
    f32::from_bits((u.wrapping_add(((u >> 16) & 1) + 0x7fff)) & 0xffff_0000)
}

/// Host copy of one layer (raw GGUF blocks).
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
    let gub = NEXP * FFN * (HIDDEN / 256) * Q5_BLK;
    Host {
        router: f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4)),
        gate: read_tensor(gguf, &n("ffn_gate_exps"), DT_Q5_K, gub),
        up: read_tensor(gguf, &n("ffn_up_exps"), DT_Q5_K, gub),
        down: read_tensor(gguf, &n("ffn_down_exps"), DT_Q6_K, NEXP * HIDDEN * (FFN / 256) * Q6_BLK),
        shg: read_tensor(gguf, &n("ffn_gate_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK),
        shu: read_tensor(gguf, &n("ffn_up_shexp"), DT_Q8_0, FFN * (HIDDEN / 32) * Q8_BLK),
        shd: read_tensor(gguf, &n("ffn_down_shexp"), DT_Q8_0, HIDDEN * (FFN / 32) * Q8_BLK),
        gis: f32s(&read_tensor(gguf, &n("ffn_gate_inp_shexp"), 0, HIDDEN * 4)),
    }
}

/// One layer on the device in the engine's layout.
struct Layer {
    router_f32: DeviceBuffer<f32>,
    router: DeviceBuffer<u16>,
    gate: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
    up: Vec<DeviceBuffer<u8>>,
    down: Vec<DeviceBuffer<u8>>, // ql, qh, scales, d
    shg: Vec<DeviceBuffer<u8>>,  // scales, values
    shu: Vec<DeviceBuffer<u8>>,
    shd: Vec<DeviceBuffer<u8>>,
    gis: DeviceBuffer<f32>,
}

const Q5K_FIELDS: [(usize, usize); 5] = [(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)];
const Q6K_FIELDS: [(usize, usize); 4] = [(0, 128), (128, 64), (192, 16), (208, 2)];

fn load_layer(gpu: &GpuDevice, h: &Host) -> Layer {
    let up8 = |v: Vec<Vec<u8>>| v.iter().map(|p| upload(gpu, p)).collect::<Vec<_>>();
    let q8 = |b: &[u8]| up8(planes(b, Q8_BLK, &[(0, 2), (2, 32)]));
    let router_f32 = upload(gpu, &h.router);
    let router = gpu.alloc::<u16>(NEXP * HIDDEN).unwrap();
    set_router(gpu, &router_f32, &router, &h.router);
    Layer {
        router_f32,
        router,
        gate: up8(planes(&h.gate, Q5_BLK, &Q5K_FIELDS)),
        up: up8(planes(&h.up, Q5_BLK, &Q5K_FIELDS)),
        down: up8(planes(&h.down, Q6_BLK, &Q6K_FIELDS)),
        shg: q8(&h.shg),
        shu: q8(&h.shu),
        shd: q8(&h.shd),
        gis: upload(gpu, &h.gis),
    }
}

/// Engine router layout: gate_inp_bf16 = laiath_esimd_f32_to_bf16_copy(gate_inp) (weights.rs).
fn set_router(gpu: &GpuDevice, f: &DeviceBuffer<f32>, b: &DeviceBuffer<u16>, host: &[f32]) {
    f.copy_from_host(host).unwrap();
    assert_eq!(unsafe { ew::laiath_esimd_f32_to_bf16_copy(f.as_ptr(), b.as_mut_ptr(), (NEXP * HIDDEN) as i32) }, 0);
    gpu.sync();
}

/// Device scratch of the chain and of the fused call.
struct Scratch {
    xb: DeviceBuffer<u16>,
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    accum: DeviceBuffer<f32>,
    accum_bf16: DeviceBuffer<u16>,
    s: Vec<DeviceBuffer<f32>>, // s_gate, s_up, s_act, s_down, s_sg, s_su, s_sa, s_sd, s_scalar
    act: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
}

impl Scratch {
    fn new(gpu: &GpuDevice) -> Self {
        let sz = [FFN, FFN, FFN, HIDDEN, FFN, FFN, FFN, HIDDEN, 1];
        Scratch {
            xb: gpu.alloc(HIDDEN).unwrap(), logits: gpu.alloc(NEXP).unwrap(), idx: gpu.alloc(K).unwrap(),
            wgt: gpu.alloc(K).unwrap(), accum: gpu.alloc(HIDDEN).unwrap(), accum_bf16: gpu.alloc(HIDDEN).unwrap(),
            s: sz.iter().map(|&n| gpu.alloc::<f32>(n).unwrap()).collect(),
            act: gpu.alloc(K * FFN).unwrap(), sha: gpu.alloc(FFN).unwrap(), ssc: gpu.alloc(1).unwrap(),
            xr: gpu.alloc(HIDDEN).unwrap(), xs: gpu.alloc(HIDDEN / 32).unwrap(), ctr: upload(gpu, &[0u32; 16]),
        }
    }
}

/// The K-quant chain of `moe_kquant` at m = 1 (moe_qwen.rs seq_len 1: bf16 router, top_k_softmax, fused).
fn chain(w: &Layer, s: &Scratch, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) {
    let n = std::ptr::null::<u8>();
    let gub = (FFN * (HIDDEN / 256) * Q5_BLK) as i64;
    let dnb = (HIDDEN * (FFN / 256) * Q6_BLK) as i64;
    let p = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let sp = |i: usize| s.s[i].as_mut_ptr();
    unsafe {
        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(x.as_ptr(), s.xb.as_mut_ptr(), HIDDEN as i32), 0);
        assert_eq!(ew::laiath_esimd_matvec_bf16(w.router.as_ptr(), s.xb.as_ptr(), s.logits.as_mut_ptr(), NEXP as i32, HIDDEN as i32), 0);
        assert_eq!(ew::laiath_top_k_softmax(s.logits.as_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), NEXP as i32, K as i32), 0);
        let rc = ew::laiath_moe_fused(
            n, n, n, n, n, n, w.gis.as_ptr(), x.as_ptr(), s.accum.as_mut_ptr(), s.idx.as_ptr(), s.wgt.as_ptr(),
            K as i32, FFN as i32, HIDDEN as i32, FFN as i32, gub, gub, dnb,
            sp(0), sp(1), sp(2), sp(3), sp(4), sp(5), sp(6), sp(7), sp(8),
            DT_Q6_K as i32, DT_Q8_0 as i32, DT_Q5_K as i32, DT_Q8_0 as i32,
            p(&w.shg, 0), p(&w.shg, 1), p(&w.shu, 0), p(&w.shu, 1), p(&w.shd, 0), p(&w.shd, 1),
            n, n, n, n, n, n,
            s.xb.as_ptr(), s.accum_bf16.as_mut_ptr(),
            n, n, n, n, n, n, n, n,
            p(&w.gate, 0), p(&w.gate, 1), p(&w.gate, 2), p(&w.gate, 3), p(&w.gate, 4),
            p(&w.up, 0), p(&w.up, 1), p(&w.up, 2), p(&w.up, 3), p(&w.up, 4),
            p(&w.shg, 0), p(&w.shg, 1), p(&w.shu, 0), p(&w.shu, 1), p(&w.shd, 0), p(&w.shd, 1),
            n, n, n, n, n, n, n, n, n, n, n, n,
            n, n, n, n,
            p(&w.down, 0), p(&w.down, 1), p(&w.down, 2), p(&w.down, 3),
            n, n,
            n, n, n, n, n,
            0, n, n, n, n, n, n, n, n, n, n, n, n);
        assert_eq!(rc, 0, "laiath_moe_fused rc");
        assert_eq!(ew::laiath_esimd_bf16_to_f32_copy(s.accum_bf16.as_ptr(), out.as_mut_ptr(), HIDDEN as i32), 0);
    }
}

/// The fused call; `x` / `out` are raw pointers so the -4 checks can pass misaligned ones.
fn fused(w: &Layer, s: &Scratch, x: *const f32, out: *mut f32, shape: (usize, usize, usize, usize)) -> i32 {
    let (hidden, ffn, n_experts, k) = shape;
    let h = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr() as *const u16;
    let b = |v: &Vec<DeviceBuffer<u8>>, i: usize| v[i].as_ptr();
    let c = |v: &Vec<DeviceBuffer<u8>>| v[1].as_ptr() as *const i8;
    unsafe {
        laiath_qwen4moe_moe_q5k_decode(
            x, w.router.as_ptr(),
            h(&w.gate, 0), h(&w.gate, 1), b(&w.gate, 2), b(&w.gate, 3), b(&w.gate, 4),
            h(&w.up, 0), h(&w.up, 1), b(&w.up, 2), b(&w.up, 3), b(&w.up, 4),
            b(&w.down, 0), b(&w.down, 1), w.down[2].as_ptr() as *const i8, h(&w.down, 3),
            h(&w.shg, 0), c(&w.shg), h(&w.shu, 0), c(&w.shu), h(&w.shd, 0), c(&w.shd), w.gis.as_ptr(),
            out, s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
            hidden as i32, ffn as i32, n_experts as i32, k as i32)
    }
}

// ------------------------------------------------ f64 oracle ------------------------------------------------

fn h2f(b: &[u8]) -> f64 { half::f16::from_le_bytes([b[0], b[1]]).to_f64() }

fn scale_min(sc: &[u8], j: usize) -> (f64, f64) {
    if j < 4 {
        ((sc[j] & 63) as f64, (sc[j + 4] & 63) as f64)
    } else {
        (((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4)) as f64, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f64)
    }
}

/// Q5_K gate/up row (HIDDEN values) of expert `e`, row `i`, from raw AOS blocks (legacy qh).
fn q5k_row(raw: &[u8], e: usize, i: usize) -> Vec<f64> {
    let nb = HIDDEN / 256;
    let mut y = vec![0f64; HIDDEN];
    for b5 in 0..nb {
        let b = &raw[((e * FFN + i) * nb + b5) * Q5_BLK..][..Q5_BLK];
        let (d, dmin) = (h2f(&b[0..2]), h2f(&b[2..4]));
        let sc = &b[4..16];
        let (qh, qs) = (&b[16..48], &b[48..176]);
        for c in 0..4 {
            let (s1, m1) = scale_min(sc, 2 * c);
            let (s2, m2) = scale_min(sc, 2 * c + 1);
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

/// Q6_K down row (FFN values) of expert `e`, output row `i`, from raw AOS blocks (ggml dequantize_row_q6_K).
fn q6k_row(raw: &[u8], e: usize, i: usize) -> Vec<f64> {
    let nb = FFN / 256;
    let mut y = vec![0f64; FFN];
    for b6 in 0..nb {
        let b = &raw[((e * HIDDEN + i) * nb + b6) * Q6_BLK..][..Q6_BLK];
        let d = h2f(&b[208..210]);
        for h in 0..2 {
            let (ql, qh) = (&b[h * 64..h * 64 + 64], &b[128 + h * 32..128 + h * 32 + 32]);
            let sc = |k: usize| (b[192 + h * 8 + k] as i8) as f64;
            let o = b6 * 256 + h * 128;
            for l in 0..32 {
                let s = l / 16;
                let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[o + l] = d * sc(s) * q1 as f64;
                y[o + l + 32] = d * sc(s + 2) * q2 as f64;
                y[o + l + 64] = d * sc(s + 4) * q3 as f64;
                y[o + l + 96] = d * sc(s + 6) * q4 as f64;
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
fn silu64(v: f64) -> f64 { v / (1.0 + (-v).exp()) }
/// bf16(x) as f64 (every kernel operand of the block is bf16(x)).
fn xb64(x: &[f32]) -> Vec<f64> { x.iter().map(|&v| bf16r(v) as f64).collect() }
/// f64 logit of expert `e` on the bf16 router row and bf16(x).
fn logit64(router: &[f32], e: usize, xb: &[f64]) -> f64 {
    router[e * HIDDEN..][..HIDDEN].iter().zip(xb).map(|(&w, &v)| bf16r(w) as f64 * v).sum()
}

/// Top-8 of `l`, larger first, ties -> lowest index.
fn top8(l: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..l.len()).collect();
    o.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
    o.truncate(K);
    o
}

/// f64 oracle of the block for input `x` on routing `sel` (softmax over the f64 logits of `sel`).
fn oracle(h: &Host, router: &[f32], x: &[f32], sel: &[usize]) -> Vec<f64> {
    let xd = xb64(x);
    let lg: Vec<f64> = sel.iter().map(|&e| logit64(router, e, &xd)).collect();
    let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = lg.iter().map(|v| (v - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let mut out = vec![0f64; HIDDEN];
    for (j, &e) in sel.iter().enumerate() {
        let act: Vec<f64> = (0..FFN)
            .map(|i| silu64(dot64(&q5k_row(&h.gate, e, i), &xd)) * dot64(&q5k_row(&h.up, e, i), &xd))
            .collect();
        let w = ex[j] / sum;
        for (i, o) in out.iter_mut().enumerate() {
            *o += w * dot64(&q6k_row(&h.down, e, i), &act);
        }
    }
    let sha: Vec<f64> = (0..FFN)
        .map(|i| silu64(dot64(&q8_row(&h.shg, i, HIDDEN), &xd)) * dot64(&q8_row(&h.shu, i, HIDDEN), &xd))
        .collect();
    let gis: Vec<f64> = h.gis.iter().map(|&v| v as f64).collect();
    let g = 1.0 / (1.0 + (-dot64(&gis, &xd)).exp());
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

fn sorted_route(idx: &[i32], wgt: &[f32]) -> Vec<(i32, f32)> {
    let mut v: Vec<(i32, f32)> = idx.iter().copied().zip(wgt.iter().copied()).collect();
    v.sort_by_key(|p| p.0);
    v
}

fn open() -> (GgufFile, GpuDevice) {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    (GgufFile::open(&path).expect("open gguf"), GpuDevice::init().expect("GPU init"))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q5k_decode_matches_chain() {
    assert_eq!(MOE_Q5K_DECODE_SHAPE, (HIDDEN, FFN, NEXP, K));
    let (gguf, gpu) = open();
    let s_ref = Scratch::new(&gpu);
    let s_new = Scratch::new(&gpu);
    let d_ref = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_out = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_x = gpu.alloc::<f32>(HIDDEN + 4).unwrap();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    for &layer in &[34usize, 38] {
        let h = load_host(&gguf, layer);
        let w = load_layer(&gpu, &h);
        let mut first: Option<Vec<f32>> = None; // fused out of input 0
        for (n, seed) in [0x71_2026u64, 0x72_2026, 0x73_2026].into_iter().enumerate() {
            let mut rng = Rng::new(seed + layer as u64);
            let x: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
            d_x.copy_from_host(&x).unwrap();
            chain(&w, &s_ref, &d_x, &d_ref);
            assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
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
            assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
            gpu.sync();
            let again = d2h(&d_out, HIDDEN);
            assert_eq!(bits(&got), bits(&again), "layer {layer} input {n}: second fused call not bit-identical");
            let xr = d2h(&s_new.xr, HIDDEN);
            assert!(xr.iter().zip(&x).all(|(a, b)| a.to_bits() == bf16r(*b).to_bits()), "layer {layer}: xr != RNE bf16(x)");
            let max_ref = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let mut max_abs = 0f32;
            for (a, b) in got.iter().zip(&want) {
                assert!(a.is_finite(), "layer {layer} input {n}: non-finite fused output");
                max_abs = max_abs.max((a - b).abs());
            }
            let sel: Vec<usize> = ni.iter().map(|&v| v as usize).collect();
            let o64 = oracle(&h, &h.router, &x, &sel);
            let (fa, mr) = err64(&got, &o64);
            let (ca, _) = err64(&want, &o64);
            println!("MOE-Q5K-DECODE layer={layer} input={n} top8={ni:?} fused_vs_chain={max_abs:.3e} max_ref={max_ref:.3e} fused_vs_f64={:.3e} chain_vs_f64={:.3e} (abs {fa:.3e} / {ca:.3e})",
                fa / mr, ca / mr);
            assert!(max_ref > 0.0, "layer {layer} input {n}: chain output is all zero");
            assert!(max_abs <= 1e-2 * max_ref, "layer {layer} input {n}: fused differs from chain: max_abs {max_abs} max_ref {max_ref}");
            assert!(fa <= 1e-3 * mr, "layer {layer} input {n}: fused off the f64 oracle: {fa} vs max {mr}");
            if n == 0 {
                first = Some(got);
            } else if n == 1 {
                // Control: input 0's fused output against input 1's chain output is far off.
                let f0 = first.as_ref().unwrap();
                let d = f0.iter().zip(&want).fold(0f32, |a, (p, q)| a.max((p - q).abs()));
                assert!(d > 1e-1 * max_ref, "layer {layer}: control: another input gives the same output ({d})");
            }
        }

        // Bad arguments: -4, no launch.
        let shp = MOE_Q5K_DECODE_SHAPE;
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, shp.1, shp.2, 4)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (1024, shp.1, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, 768, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, d_x.as_ptr(), d_out.as_mut_ptr(), (shp.0, shp.1, 128, shp.3)), -4);
        assert_eq!(fused(&w, &s_new, unsafe { d_x.as_ptr().add(1) }, d_out.as_mut_ptr(), shp), -4);
        assert_eq!(fused(&w, &s_new, std::ptr::null(), d_out.as_mut_ptr(), shp), -4);
    }
    println!("*** PASS (qwen4moe moe q5k decode) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q5k_decode_stress_oracle() {
    const NIN: usize = 6;
    let (gguf, gpu) = open();
    let s_ref = Scratch::new(&gpu);
    let s_new = Scratch::new(&gpu);
    let d_tmp = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_outs: Vec<DeviceBuffer<f32>> = (0..NIN).map(|_| gpu.alloc::<f32>(HIDDEN).unwrap()).collect();
    let d_xs: Vec<DeviceBuffer<f32>> = (0..NIN).map(|_| gpu.alloc::<f32>(HIDDEN).unwrap()).collect();
    let (mut worst_fused, mut worst_chain) = (0f64, 0f64);
    for &layer in &[32usize, 36, 39] {
        let h = load_host(&gguf, layer);
        let w = load_layer(&gpu, &h);
        let xs: Vec<Vec<f32>> = (0..NIN)
            .map(|n| {
                let mut rng = Rng::new(0x7_7E55 + (layer * 16 + n) as u64);
                let sc = [1.0f32, 0.05, 8.0, 1.0, 0.5, 2.0][n];
                (0..HIDDEN).map(|_| sc * rng.normal()).collect()
            })
            .collect();
        for n in 0..NIN {
            d_xs[n].copy_from_host(&xs[n]).unwrap();
        }
        // NIN fused calls queued with no host sync in between (scratch reused across them).
        for n in 0..NIN {
            assert_eq!(fused(&w, &s_new, d_xs[n].as_ptr(), d_outs[n].as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
        }
        gpu.sync();
        let outs: Vec<Vec<f32>> = d_outs.iter().map(|b| d2h(b, HIDDEN)).collect();
        for n in 0..NIN {
            assert_eq!(fused(&w, &s_new, d_xs[n].as_ptr(), d_tmp.as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
            gpu.sync();
            let again = d2h(&d_tmp, HIDDEN);
            assert!(again.iter().zip(&outs[n]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "layer {layer} input {n}: queued vs single call not bit-identical");
            let lg = d2h(&s_new.logits, NEXP);
            let ni: Vec<usize> = d2h(&s_new.idx, K).iter().map(|&v| v as usize).collect();
            let sel = top8(&lg);
            assert_eq!(ni, sel, "layer {layer} input {n}: fused idx != lowest-index top-8 of its own logits");
            let xd = xb64(&xs[n]);
            let lerr = (0..NEXP).fold(0f64, |a, e| {
                let l64 = logit64(&h.router, e, &xd);
                a.max((l64 - lg[e] as f64).abs() / (1.0 + l64.abs()))
            });
            assert!(lerr < 1e-4, "layer {layer} input {n}: fused logits off f64 by {lerr}");
            let want = oracle(&h, &h.router, &xs[n], &sel);
            chain(&w, &s_ref, &d_xs[n], &d_tmp);
            gpu.sync();
            let ch = d2h(&d_tmp, HIDDEN);
            let (fa, mr) = err64(&outs[n], &want);
            let (ca, _) = err64(&ch, &want);
            println!("MOE-Q5K-STRESS layer={layer} input={n} fused_vs_f64={:.3e} chain_vs_f64={:.3e} max_ref={mr:.3e} logit_err={lerr:.1e} top8={ni:?}",
                fa / mr, ca / mr);
            worst_fused = worst_fused.max(fa / mr);
            worst_chain = worst_chain.max(ca / mr);
            assert!(fa <= 1e-3 * mr, "layer {layer} input {n}: fused off the f64 oracle: {fa} vs max {mr}");
        }

        // Exact ties: router row of rank r+1 := row of rank r (identical bf16 rows give identical f32 logits).
        if layer == 32 || layer == 39 {
            let lg = d2h(&s_new.logits, NEXP); // logits of the last input
            let x = &xs[NIN - 1];
            let mut ord: Vec<usize> = (0..NEXP).collect();
            ord.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
            for (ra, rb) in [(7usize, 8usize), (0, 1)] {
                let (p, q) = (ord[ra], ord[rb]);
                let mut r2 = h.router.clone();
                let src = r2[p * HIDDEN..][..HIDDEN].to_vec();
                r2[q * HIDDEN..][..HIDDEN].copy_from_slice(&src);
                set_router(&gpu, &w.router_f32, &w.router, &r2);
                assert_eq!(fused(&w, &s_new, d_xs[NIN - 1].as_ptr(), d_tmp.as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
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
                let cl = d2h(&s_ref.logits, NEXP);
                let chain_tied = cl[p].to_bits() == cl[q].to_bits();
                // Host replay of the chain's streaming min-heap (element_wise.cpp top_k_gating_row_esimd: seed with
                // 0..7, replace the lowest-slot minimum when v > min) on the chain's own logits.
                let (mut hv, mut hi): (Vec<f32>, Vec<usize>) = (cl[..K].to_vec(), (0..K).collect());
                for (i, &v) in cl.iter().enumerate().skip(K) {
                    let mn = hv.iter().cloned().fold(f32::INFINITY, f32::min);
                    if v > mn {
                        let pos = hv.iter().position(|&h| h == mn).unwrap();
                        hv[pos] = v;
                        hi[pos] = i;
                    }
                }
                println!("MOE-Q5K-TIE layer={layer} ranks={ra}/{rb} experts={p}/{q} fused_idx={ni:?} chain_idx={ci:?} host_heap_idx={hi:?} chain_logits={:e}/{:e} chain_tied={chain_tied} fused_vs_f64={:.3e}",
                    cl[p], cl[q], fa / mr);
                // On an exact tie the fused kernel keeps the lowest index (as the round-4 / round-5 kernels). The chain's
                // heap is not a lowest-index rule (the line above prints both); only the fused rule is asserted.
                assert!(fa <= 1e-3 * mr, "layer {layer} tie: fused off the f64 oracle: {fa} vs {mr}");
            }
            set_router(&gpu, &w.router_f32, &w.router, &h.router);
        }

        // NaN input: rc 0, every expert id in range, no device fault.
        if layer == 32 {
            d_tmp.copy_from_host(&vec![f32::NAN; HIDDEN]).unwrap();
            assert_eq!(fused(&w, &s_new, d_tmp.as_ptr(), d_outs[0].as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
            gpu.sync();
            let ni = d2h(&s_new.idx, K);
            println!("MOE-Q5K-NAN idx={ni:?}");
            assert!(ni.iter().all(|&v| (0..NEXP as i32).contains(&v)), "NaN input: expert id out of range {ni:?}");
            // The arrival ticket is back at 0 and a finite input after the NaN call reproduces its earlier output.
            assert_eq!(d2h(&s_new.ctr, 1)[0], 0, "NaN input: arrival ticket not reset");
            assert_eq!(fused(&w, &s_new, d_xs[1].as_ptr(), d_tmp.as_mut_ptr(), MOE_Q5K_DECODE_SHAPE), 0);
            gpu.sync();
            assert!(d2h(&d_tmp, HIDDEN).iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "call after the NaN input differs from the earlier call on the same input");
        }
    }
    println!("MOE-Q5K-STRESS worst fused_vs_f64={worst_fused:.3e} chain_vs_f64={worst_chain:.3e}");
    println!("*** PASS (qwen4moe moe q5k decode stress oracle) ***");
}
