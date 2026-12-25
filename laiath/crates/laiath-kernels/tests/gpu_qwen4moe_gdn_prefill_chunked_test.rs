// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe prefill GDN core, chunked on XMX (`laiath_qwen4moe_gdn_prefill_chunked`,
//! sycl/esimd_qwen4moe_gdn_prefill.cpp) against the f32 chain it replaces in layers/gdn.rs `gdn_forward`
//! (after the input projections): laiath_esimd_transpose_seq_chfirst_f32 -> laiath_conv1d_depthwise_with_state
//! -> laiath_esimd_silu -> laiath_esimd_qkv_split_expand_seq_v2 -> laiath_gdn_gate -> laiath_esimd_sigmoid (beta)
//! -> laiath_esimd_gated_delta_net (sequential, f32 state in place) -> laiath_esimd_rms_norm -> laiath_sigmoid (z)
//! -> laiath_esimd_mul.
//!
//! Real conv / gate / norm weights of two GDN layers (the third and the last) of the GGUF named by
//! `LAIATH_Q4M_GGUF` (first shard); inputs from the real Q8_0 input projections (oneDNN prefill GEMM) of
//! x = N(0,1) * attn_norm gamma. Both paths start from zero recurrent / conv state and run the same sequence of
//! prefill calls m = 37, 500, 2048, 16, 5, 100 (pos 0, then continuing from a non-zero state at pos > 0;
//! m mostly not a multiple of the 16-token chunk), each on its own states. Every call:
//!   conv history bit-identical to the chain; recurrent state rel. Frobenius error <= 5e-5 and max abs error
//!   <= 1e-4 * max |state|; output rel. Frobenius error <= 5e-5 and max abs error <= 2e-4 * max |out|;
//!   out_bf16 == RNE_bf16(out_f32) bit for bit; a second fused call from the same states is bit-identical.
//! Tolerance: the chunked form re-associates the recurrence and runs the four state products as bf16x3 on XMX
//! (hi/lo RNE split, f32 accumulation: ~2^-16 = 1.5e-5 relative per product, the lo*lo term dropped); measured
//! ~4e-6 rel. vs an f64 reference in the standalone harness (the sequential f32 chain itself: ~2.5e-7), so the
//! bounds are ~10x the expected error and still ~100x below what a bf16 (single) product would give (~2e-3).
//! Controls: every call moves the state by far more than the state bound (the comparison is not vacuous).
//! Then the -4 argument contract.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_gdn_prefill_chunked_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise::{
    laiath_conv1d_depthwise_with_state, laiath_esimd_mul, laiath_esimd_qkv_split_expand_seq_v2,
    laiath_esimd_rms_norm, laiath_esimd_sigmoid, laiath_esimd_silu, laiath_esimd_transpose_seq_chfirst_f32,
    laiath_gdn_gate, laiath_sigmoid,
};
use laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_f32in;
use laiath_kernels::qwen4moe::{laiath_qwen4moe_gdn_prefill_chunked, GDN_PREFILL_CHUNKED_SHAPE};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const QKV: usize = 8192;
const GATE: usize = 4096;
const NV: usize = 32;
const NQK: usize = 16;
const SK: usize = 128;
const VD: usize = NV * SK;
const ST: usize = NV * SK * SK;
const CS: usize = QKV * 3;
const Q8_BLK: usize = 34;
const DT_Q8_0: u32 = 8;
const MS: [usize; 6] = [37, 500, 2048, 16, 5, 100];
const MMAX: usize = 2048;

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
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}

fn read_raw(gguf: &GgufFile, name: &str, nbytes: usize) -> (u32, Vec<u8>) {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    (t.dtype, b)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// F32 / F16 tensor of `n` elements as f32.
fn read_f32(gguf: &GgufFile, name: &str, n: usize) -> Vec<f32> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.n_elements as usize, n, "{name}: {} elements, want {n}", t.n_elements);
    match t.dtype {
        0 => read_raw(gguf, name, n * 4).1.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        1 => read_raw(gguf, name, n * 2).1.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        d => panic!("{name}: dtype {d} is not F32 / F16"),
    }
}

/// Q8_0 AOS blocks (34 B) -> SOA (scales fp16 bytes, values int8), as the engine's SOA conversion.
fn soa(b: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(b.len() % Q8_BLK, 0);
    let mut sc = Vec::with_capacity(b.len() / Q8_BLK * 2);
    let mut va = Vec::with_capacity(b.len() / Q8_BLK * 32);
    for blk in b.chunks_exact(Q8_BLK) {
        sc.extend_from_slice(&blk[..2]);
        va.extend_from_slice(&blk[2..]);
    }
    (sc, va)
}

struct Q8 { sc: DeviceBuffer<u8>, va: DeviceBuffer<u8>, n: usize }
impl Q8 {
    fn new(gpu: &GpuDevice, aos: &[u8], n: usize) -> Self {
        let (s, v) = soa(aos);
        Q8 { sc: upload(gpu, &s), va: upload(gpu, &v), n }
    }
    /// out[m][n] = x[m][HIDDEN] W^T (oneDNN prefill GEMM, bf16 x s8).
    fn gemm(&self, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, m: usize) {
        let rc = unsafe {
            laiath_onednn_prefill_dense_q8_0_f32in(self.sc.as_ptr() as *const u16, self.va.as_ptr() as *const i8,
                x.as_ptr(), out.as_mut_ptr(), m as i32, self.n as i32, HIDDEN as i32, 0)
        };
        assert_eq!(rc, 0, "input projection GEMM rc");
    }
}

struct Layer {
    qkv: Q8, gate: Q8, alpha: Q8, beta: Q8,
    conv_w: DeviceBuffer<f32>, ssm_a: DeviceBuffer<f32>, dt_bias: DeviceBuffer<f32>, ssm_norm: DeviceBuffer<f32>,
    gamma: Vec<f32>,
}

fn load_layer(gguf: &GgufFile, gpu: &GpuDevice, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}");
    let rb = HIDDEN / 32 * Q8_BLK;
    let (dt, qg) = read_raw(gguf, &n("attn_qkv_gate.weight"), (QKV + GATE) * rb);
    assert_eq!(dt, DT_Q8_0, "layer {l} attn_qkv_gate dtype");
    let (dt, ba) = read_raw(gguf, &n("ssm_beta_alpha.weight"), 2 * NV * rb);
    assert_eq!(dt, DT_Q8_0, "layer {l} ssm_beta_alpha dtype");
    let gname = n("attn_norm.weight");
    let gamma = if gguf.tensor_info(&gname).is_some() { read_f32(gguf, &gname, HIDDEN) } else { vec![1.0; HIDDEN] };
    Layer {
        qkv: Q8::new(gpu, &qg[..QKV * rb], QKV),
        gate: Q8::new(gpu, &qg[QKV * rb..], GATE),
        beta: Q8::new(gpu, &ba[..NV * rb], NV),
        alpha: Q8::new(gpu, &ba[NV * rb..], NV),
        conv_w: upload(gpu, &read_f32(gguf, &n("ssm_conv1d.weight"), QKV * 4)),
        ssm_a: upload(gpu, &read_f32(gguf, &n("ssm_a"), NV)),
        dt_bias: upload(gpu, &read_f32(gguf, &n("ssm_dt.bias"), NV)),
        ssm_norm: upload(gpu, &read_f32(gguf, &n("ssm_norm.weight"), SK)),
        gamma,
    }
}

/// Inputs of one call (input projection outputs), [MMAX] rows.
struct Inputs { x: DeviceBuffer<f32>, qkv: DeviceBuffer<f32>, alpha: DeviceBuffer<f32>, beta: DeviceBuffer<f32>, z: DeviceBuffer<f32> }

/// Chain scratch (as the engine's own scratch buffers).
struct Chain {
    qkv_conv: DeviceBuffer<f32>, conv_out: DeviceBuffer<f32>, q_exp: DeviceBuffer<f32>, k_exp: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>, g: DeviceBuffer<f32>, b: DeviceBuffer<f32>, o: DeviceBuffer<f32>, y: DeviceBuffer<f32>,
    zs: DeviceBuffer<f32>,
}

/// The engine's chain (layers/gdn.rs f32 path before this change); state / conv_state in place, out -> c.y.
fn chain(w: &Layer, i: &Inputs, state: &DeviceBuffer<f32>, cs: &DeviceBuffer<f32>, c: &Chain, m: usize) {
    let mi = m as i32;
    unsafe {
        assert_eq!(laiath_esimd_transpose_seq_chfirst_f32(i.qkv.as_ptr(), c.qkv_conv.as_mut_ptr(), mi, QKV as i32), 0);
        assert_eq!(laiath_conv1d_depthwise_with_state(c.qkv_conv.as_ptr(), w.conv_w.as_ptr(), c.conv_out.as_mut_ptr(),
            QKV as i32, mi, 4, cs.as_mut_ptr(), 1), 0);
        assert_eq!(laiath_esimd_silu(c.conv_out.as_ptr(), c.conv_out.as_mut_ptr(), (QKV * m) as i32), 0);
        assert_eq!(laiath_esimd_qkv_split_expand_seq_v2(c.conv_out.as_ptr(), c.q_exp.as_mut_ptr(), c.k_exp.as_mut_ptr(),
            c.v.as_mut_ptr(), mi, NQK as i32, NV as i32, SK as i32), 0);
        assert_eq!(laiath_gdn_gate(i.alpha.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), c.g.as_mut_ptr(), (m * NV) as i32, NV as i32), 0);
        assert_eq!(laiath_esimd_sigmoid(i.beta.as_ptr(), c.b.as_mut_ptr(), (m * NV) as i32), 0);
        assert_eq!(laiath_esimd_gated_delta_net(c.q_exp.as_ptr(), c.k_exp.as_ptr(), c.v.as_ptr(), c.g.as_ptr(), c.b.as_ptr(),
            state.as_mut_ptr(), c.o.as_mut_ptr(), mi, NV as i32, NQK as i32, SK as i32, SK as i32, 1.0 / (SK as f32).sqrt()), 0);
        assert_eq!(laiath_esimd_rms_norm(c.o.as_ptr(), w.ssm_norm.as_ptr(), c.y.as_mut_ptr(), (m * NV) as i32, SK as i32, 1e-6), 0);
        assert_eq!(laiath_sigmoid(i.z.as_ptr(), c.zs.as_mut_ptr(), (m * GATE) as i32), 0);
        assert_eq!(laiath_esimd_mul(c.y.as_ptr(), c.zs.as_ptr(), c.y.as_mut_ptr(), (m * VD) as i32), 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_raw(w: &Layer, i: &Inputs, cs: *mut f32, state: *mut f32, ob: *mut u16, of: *mut f32, m: i32,
             shape: (usize, usize, usize)) -> i32 {
    unsafe {
        laiath_qwen4moe_gdn_prefill_chunked(i.qkv.as_ptr(), i.alpha.as_ptr(), i.beta.as_ptr(), i.z.as_ptr(),
            w.conv_w.as_ptr(), cs, w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), state, ob, of, m,
            shape.0 as i32, shape.1 as i32, shape.2 as i32)
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())) }
fn max_abs(a: &[f32]) -> f32 { a.iter().fold(0f32, |m, v| m.max(v.abs())) }
fn rel_fro(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (p, q) in a.iter().zip(b) { n += ((p - q) as f64).powi(2); d += (*q as f64).powi(2); }
    (n / d.max(1e-300)).sqrt()
}
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }
fn rne_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_gdn_prefill_chunked_matches_chain() {
    assert_eq!(GDN_PREFILL_CHUNKED_SHAPE, (NQK, NV, SK));
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let gdn_layers: Vec<usize> = (0..64).filter(|l| gguf.tensor_info(&format!("blk.{l}.attn_qkv_gate.weight")).is_some()).collect();
    assert!(gdn_layers.len() >= 3, "GGUF has {} GDN layers", gdn_layers.len());
    let layers = [gdn_layers[2], *gdn_layers.last().unwrap()];

    let inp = Inputs {
        x: gpu.alloc::<f32>(MMAX * HIDDEN).unwrap(), qkv: gpu.alloc::<f32>(MMAX * QKV).unwrap(),
        alpha: gpu.alloc::<f32>(MMAX * NV).unwrap(), beta: gpu.alloc::<f32>(MMAX * NV).unwrap(),
        z: gpu.alloc::<f32>(MMAX * GATE).unwrap(),
    };
    let c = Chain {
        qkv_conv: gpu.alloc::<f32>(MMAX * QKV).unwrap(), conv_out: gpu.alloc::<f32>(MMAX * QKV).unwrap(),
        q_exp: gpu.alloc::<f32>(MMAX * VD).unwrap(), k_exp: gpu.alloc::<f32>(MMAX * VD).unwrap(),
        v: gpu.alloc::<f32>(MMAX * VD).unwrap(), g: gpu.alloc::<f32>(MMAX * NV).unwrap(),
        b: gpu.alloc::<f32>(MMAX * NV).unwrap(), o: gpu.alloc::<f32>(MMAX * VD).unwrap(),
        y: gpu.alloc::<f32>(MMAX * VD).unwrap(), zs: gpu.alloc::<f32>(MMAX * GATE).unwrap(),
    };
    let out_f = gpu.alloc::<f32>(MMAX * VD).unwrap();
    let out_b = gpu.alloc::<u16>(MMAX * VD).unwrap();

    for &l in &layers {
        let w = load_layer(&gguf, &gpu, l);
        let mut rng = Rng::new(20261208 + l as u64);
        let (st_c, cs_c) = (upload(&gpu, &vec![0f32; ST]), upload(&gpu, &vec![0f32; CS]));
        let (st_f, cs_f) = (upload(&gpu, &vec![0f32; ST]), upload(&gpu, &vec![0f32; CS]));
        let mut pos = 0usize;
        for &m in &MS {
            let x: Vec<f32> = (0..m * HIDDEN).map(|i| rng.normal() * w.gamma[i % HIDDEN]).collect();
            inp.x.copy_from_host(&x).unwrap();
            w.qkv.gemm(&inp.x, &inp.qkv, m);
            w.gate.gemm(&inp.x, &inp.z, m);
            w.alpha.gemm(&inp.x, &inp.alpha, m);
            w.beta.gemm(&inp.x, &inp.beta, m);
            gpu.sync();
            let st_in = d2h(&st_f, ST);
            let cs_in = d2h(&cs_f, CS);
            chain(&w, &inp, &st_c, &cs_c, &c, m);
            assert_eq!(fused_raw(&w, &inp, cs_f.as_mut_ptr(), st_f.as_mut_ptr(), out_b.as_mut_ptr(), out_f.as_mut_ptr(),
                m as i32, GDN_PREFILL_CHUNKED_SHAPE), 0, "layer {l} m {m}: fused rc");
            gpu.sync();
            let (o_want, o_got) = (d2h(&c.y, m * VD), d2h(&out_f, m * VD));
            let o_bf = d2h(&out_b, m * VD);
            let (s_want, s_got) = (d2h(&st_c, ST), d2h(&st_f, ST));
            let (c_want, c_got) = (d2h(&cs_c, CS), d2h(&cs_f, CS));
            assert!(o_got.iter().chain(&s_got).all(|v| v.is_finite()), "layer {l} m {m}: non-finite fused output");
            assert_eq!(bits(&c_got), bits(&c_want), "layer {l} m {m}: conv history differs from the chain");
            assert!(o_got.iter().zip(&o_bf).all(|(f, b)| rne_bf16(*f) == *b), "layer {l} m {m}: out_bf16 != RNE(out_f32)");
            let (s_rel, s_max, s_ref) = (rel_fro(&s_got, &s_want), max_abs_diff(&s_got, &s_want), max_abs(&s_want));
            let (o_rel, o_max, o_ref) = (rel_fro(&o_got, &o_want), max_abs_diff(&o_got, &o_want), max_abs(&o_want));
            let s_step = max_abs_diff(&s_want, &st_in);
            println!("GDN-PF layer={l} pos={pos} m={m}: state rel_fro={s_rel:.3e} max_abs={s_max:.3e} (|S| max {s_ref:.3e}, \
                      call moves S by {s_step:.3e}); out rel_fro={o_rel:.3e} max_abs={o_max:.3e} (|out| max {o_ref:.3e})");
            assert!(s_rel <= 5e-5 && s_max <= 1e-4 * s_ref, "layer {l} m {m}: state differs from the chain");
            assert!(o_rel <= 5e-5 && o_max <= 2e-4 * o_ref, "layer {l} m {m}: out differs from the chain");
            assert!(s_step > 100.0 * 1e-4 * s_ref, "layer {l} m {m}: control: the call barely moves the state ({s_step})");
            // A second fused call from the same states is bit-identical.
            let st_after = s_got.clone();
            st_f.copy_from_host(&st_in).unwrap();
            cs_f.copy_from_host(&cs_in).unwrap();
            assert_eq!(fused_raw(&w, &inp, cs_f.as_mut_ptr(), st_f.as_mut_ptr(), out_b.as_mut_ptr(), out_f.as_mut_ptr(),
                m as i32, GDN_PREFILL_CHUNKED_SHAPE), 0);
            gpu.sync();
            assert_eq!(bits(&d2h(&out_f, m * VD)), bits(&o_got), "layer {l} m {m}: second fused call out not bit-identical");
            assert_eq!(bits(&d2h(&st_f, ST)), bits(&st_after), "layer {l} m {m}: second fused call state not bit-identical");
            assert_eq!(bits(&d2h(&cs_f, CS)), bits(&c_got), "layer {l} m {m}: second fused call conv state not bit-identical");
            pos += m;
        }

        // Bad arguments: -4, nothing launched (the state must stay untouched).
        let st0 = d2h(&st_f, ST);
        let sh = GDN_PREFILL_CHUNKED_SHAPE;
        let (cs_p, s_p, ob_p, of_p) = (cs_f.as_mut_ptr(), st_f.as_mut_ptr(), out_b.as_mut_ptr(), out_f.as_mut_ptr());
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, ob_p, of_p, 16, (8, sh.1, sh.2)), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, ob_p, of_p, 16, (sh.0, 16, sh.2)), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, ob_p, of_p, 16, (sh.0, sh.1, 64)), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, ob_p, of_p, 0, sh), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, std::ptr::null_mut(), ob_p, of_p, 16, sh), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, std::ptr::null_mut(), std::ptr::null_mut(), 16, sh), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, s_p, ob_p, unsafe { of_p.add(1) }, 16, sh), -4);
        assert_eq!(fused_raw(&w, &inp, cs_p, unsafe { s_p.add(2) }, ob_p, of_p, 16, sh), -4);
        gpu.sync();
        assert_eq!(bits(&d2h(&st_f, ST)), bits(&st0), "layer {l}: a refused call changed the state");
    }
    println!("*** PASS (qwen4moe gdn prefill chunked) ***");
}
