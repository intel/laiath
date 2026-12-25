// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode GDN core in two launches (`laiath_qwen4moe_gdn_core_decode`,
//! sycl/esimd_qwen4moe_gdn_core_decode.cpp) against the 10-launch F32 chain it replaces in
//! forward/qwen4moe_gdn.rs `gdn_decode_fused_inproj` steps 5-13:
//! laiath_conv1d_decode_silu -> laiath_qkv_split_expand -> laiath_gdn_gate -> laiath_esimd_sigmoid (beta)
//! -> laiath_esimd_gated_delta_net (f32 state in place) -> laiath_esimd_rms_norm -> laiath_sigmoid (gate)
//! -> laiath_esimd_mul -> laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd (ssm_out).
//!
//! Real weights of two GDN layers (the third and the last GDN layer) of the GGUF named by `LAIATH_Q4M_GGUF`
//! (first shard), Q8_0 projections in the engine's SOA layout. Inputs come from the fused input projection
//! (`laiath_qwen4moe_gdn_inproj_decode`) on x_t = N(0,1) * attn_norm gamma. The chain warms the recurrent
//! state and the conv state for 64 steps from zero; the fused kernel then starts from a copy of those states
//! and both run 10 further consecutive steps on their own states (conv state ping-pong as the engine).
//! Every step: conv_state_new bit-identical to the chain, state within 1e-5 abs (|state| reaches ~0.4) and
//! out within 1e-4 of max |out| of the chain; a second fused call on the same inputs is bit-identical.
//! Controls: each step changes the state by far more than the state bound, and the fused out of step t
//! against the chain out of step t + 1 is far off (the comparisons are not vacuous). Then the -4 argument
//! contract (shape, null, alignment, overlapping ranges).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_gdn_core_decode_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::elementwise::{
    laiath_conv1d_decode_silu, laiath_esimd_mul, laiath_esimd_rms_norm, laiath_esimd_sigmoid, laiath_gdn_gate,
    laiath_qkv_split_expand, laiath_sigmoid,
};
use laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_gdn_core_decode, laiath_qwen4moe_gdn_inproj_decode, GDN_CORE_DECODE_SCRATCH,
    GDN_CORE_DECODE_SHAPE,
};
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
const WARM: usize = 64;
const STEPS: usize = 10;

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

struct Q8 { sc: DeviceBuffer<u8>, va: DeviceBuffer<u8> }
impl Q8 {
    fn new(gpu: &GpuDevice, aos: &[u8]) -> Self {
        let (s, v) = soa(aos);
        Q8 { sc: upload(gpu, &s), va: upload(gpu, &v) }
    }
    fn s16(&self) -> *const u16 { self.sc.as_ptr() as *const u16 }
    fn v8(&self) -> *const i8 { self.va.as_ptr() as *const i8 }
}

struct Layer {
    qkv: Q8, gate: Q8, alpha: Q8, beta: Q8, ssm_out: Q8,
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
    let (dt, so) = read_raw(gguf, &n("ssm_out.weight"), HIDDEN * (VD / 32) * Q8_BLK);
    assert_eq!(dt, DT_Q8_0, "layer {l} ssm_out dtype");
    let gname = n("attn_norm.weight");
    let gamma = if gguf.tensor_info(&gname).is_some() { read_f32(gguf, &gname, HIDDEN) } else { vec![1.0; HIDDEN] };
    Layer {
        qkv: Q8::new(gpu, &qg[..QKV * rb]),
        gate: Q8::new(gpu, &qg[QKV * rb..]),
        beta: Q8::new(gpu, &ba[..NV * rb]),
        alpha: Q8::new(gpu, &ba[NV * rb..]),
        ssm_out: Q8::new(gpu, &so),
        conv_w: upload(gpu, &read_f32(gguf, &n("ssm_conv1d.weight"), QKV * 4)),
        ssm_a: upload(gpu, &read_f32(gguf, &n("ssm_a"), NV)),
        dt_bias: upload(gpu, &read_f32(gguf, &n("ssm_dt.bias"), NV)),
        ssm_norm: upload(gpu, &read_f32(gguf, &n("ssm_norm.weight"), SK)),
        gamma,
    }
}

/// Per-step inputs (fused input projection outputs).
struct Inputs { x: DeviceBuffer<f32>, qkv: DeviceBuffer<f32>, alpha: DeviceBuffer<f32>, beta: DeviceBuffer<f32>, gate: DeviceBuffer<f32> }

/// One state set: recurrent state, conv state ping-pong.
struct States { state: DeviceBuffer<f32>, cs: DeviceBuffer<f32>, csn: DeviceBuffer<f32> }
impl States {
    fn zero(gpu: &GpuDevice) -> Self {
        States { state: upload(gpu, &vec![0f32; ST]), cs: upload(gpu, &vec![0f32; CS]), csn: upload(gpu, &vec![0f32; CS]) }
    }
    fn swap(&mut self) { std::mem::swap(&mut self.cs, &mut self.csn); }
}

/// Chain scratch (as the engine's own scratch buffers).
struct ChainScratch {
    conv_out: DeviceBuffer<f32>, q_exp: DeviceBuffer<f32>, k_exp: DeviceBuffer<f32>, v: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>, beta_s: DeviceBuffer<f32>, gate_s: DeviceBuffer<f32>, norm_buf: DeviceBuffer<f32>,
    gdn_out: DeviceBuffer<f32>,
}

fn inproj(w: &Layer, i: &Inputs) {
    let rc = unsafe {
        laiath_qwen4moe_gdn_inproj_decode(
            i.x.as_ptr(), w.qkv.s16(), w.qkv.v8(), w.alpha.s16(), w.alpha.v8(), w.beta.s16(), w.beta.v8(),
            w.gate.s16(), w.gate.v8(), i.qkv.as_mut_ptr(), i.alpha.as_mut_ptr(), i.beta.as_mut_ptr(),
            i.gate.as_mut_ptr(), QKV as i32, NV as i32, GATE as i32, HIDDEN as i32)
    };
    assert_eq!(rc, 0, "inproj rc");
}

/// The engine's chain (gdn_decode_fused_inproj steps 5-13 before this change), writes `out`.
fn chain(w: &Layer, i: &Inputs, s: &States, c: &ChainScratch, out: &DeviceBuffer<f32>) {
    unsafe {
        assert_eq!(laiath_conv1d_decode_silu(s.cs.as_ptr(), i.qkv.as_ptr(), w.conv_w.as_ptr(), c.conv_out.as_mut_ptr(), s.csn.as_mut_ptr(), QKV as i32), 0);
        assert_eq!(laiath_qkv_split_expand(c.conv_out.as_ptr(), c.q_exp.as_mut_ptr(), c.k_exp.as_mut_ptr(), c.v.as_mut_ptr(), NQK as i32, NV as i32, SK as i32), 0);
        assert_eq!(laiath_gdn_gate(i.alpha.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), c.g.as_mut_ptr(), NV as i32, NV as i32), 0);
        assert_eq!(laiath_esimd_sigmoid(i.beta.as_ptr(), c.beta_s.as_mut_ptr(), NV as i32), 0);
        assert_eq!(laiath_esimd_gated_delta_net(c.q_exp.as_ptr(), c.k_exp.as_ptr(), c.v.as_ptr(), c.g.as_ptr(), c.beta_s.as_ptr(),
            s.state.as_mut_ptr(), c.norm_buf.as_mut_ptr(), 1, NV as i32, NQK as i32, SK as i32, SK as i32, 1.0 / (SK as f32).sqrt()), 0);
        assert_eq!(laiath_esimd_rms_norm(c.norm_buf.as_ptr(), w.ssm_norm.as_ptr(), c.gdn_out.as_mut_ptr(), NV as i32, SK as i32, 1e-6), 0);
        assert_eq!(laiath_sigmoid(i.gate.as_ptr(), c.gate_s.as_mut_ptr(), GATE as i32), 0);
        assert_eq!(laiath_esimd_mul(c.gdn_out.as_ptr(), c.gate_s.as_ptr(), c.gdn_out.as_mut_ptr(), VD as i32), 0);
        assert_eq!(laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(w.ssm_out.sc.as_ptr(), w.ssm_out.va.as_ptr(),
            c.gdn_out.as_ptr(), out.as_mut_ptr(), HIDDEN as i32, VD as i32), 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_raw(
    w: &Layer, i: &Inputs, state: *mut f32, cs: *const f32, csn: *mut f32, out: *mut f32,
    o: *mut f32, part: *mut f32, shape: (usize, usize, usize, usize),
) -> i32 {
    unsafe {
        laiath_qwen4moe_gdn_core_decode(
            i.qkv.as_ptr(), i.alpha.as_ptr(), i.beta.as_ptr(), i.gate.as_ptr(), cs, state, w.conv_w.as_ptr(),
            w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.ssm_out.s16(), w.ssm_out.v8(),
            out, csn, o, part, shape.0 as i32, shape.1 as i32, shape.2 as i32, shape.3 as i32)
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()))
}

fn max_abs(a: &[f32]) -> f32 { a.iter().fold(0f32, |m, v| m.max(v.abs())) }

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_gdn_core_decode_matches_chain() {
    assert_eq!(GDN_CORE_DECODE_SHAPE, (NQK, NV, SK, HIDDEN));
    assert_eq!(GDN_CORE_DECODE_SCRATCH, (VD, NV * 64));
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let gdn_layers: Vec<usize> = (0..64).filter(|l| gguf.tensor_info(&format!("blk.{l}.attn_qkv_gate.weight")).is_some()).collect();
    assert!(gdn_layers.len() >= 3, "GGUF has {} GDN layers", gdn_layers.len());
    let layers = [gdn_layers[2], *gdn_layers.last().unwrap()];

    let inp = Inputs {
        x: gpu.alloc::<f32>(HIDDEN).unwrap(), qkv: gpu.alloc::<f32>(QKV).unwrap(), alpha: gpu.alloc::<f32>(NV).unwrap(),
        beta: gpu.alloc::<f32>(NV).unwrap(), gate: gpu.alloc::<f32>(GATE).unwrap(),
    };
    let c = ChainScratch {
        conv_out: gpu.alloc::<f32>(QKV).unwrap(), q_exp: gpu.alloc::<f32>(VD).unwrap(), k_exp: gpu.alloc::<f32>(VD).unwrap(),
        v: gpu.alloc::<f32>(VD).unwrap(), g: gpu.alloc::<f32>(NV).unwrap(), beta_s: gpu.alloc::<f32>(NV).unwrap(),
        gate_s: gpu.alloc::<f32>(GATE).unwrap(), norm_buf: gpu.alloc::<f32>(VD).unwrap(), gdn_out: gpu.alloc::<f32>(VD).unwrap(),
    };
    let (n_o, n_part) = GDN_CORE_DECODE_SCRATCH;
    let o_s = gpu.alloc::<f32>(n_o).unwrap();
    let part_s = gpu.alloc::<f32>(n_part).unwrap();
    let out_c = gpu.alloc::<f32>(HIDDEN).unwrap();
    let out_f = gpu.alloc::<f32>(HIDDEN).unwrap();

    for &l in &layers {
        let w = load_layer(&gguf, &gpu, l);
        let mut rng = Rng::new(20261207 + l as u64);
        let new_x = |rng: &mut Rng| -> Vec<f32> { (0..HIDDEN).map(|j| rng.normal() * w.gamma[j]).collect() };
        // Warm both states with the chain from zero.
        let mut sc = States::zero(&gpu);
        for _ in 0..WARM {
            inp.x.copy_from_host(&new_x(&mut rng)).unwrap();
            inproj(&w, &inp);
            chain(&w, &inp, &sc, &c, &out_c);
            sc.swap();
        }
        gpu.sync();
        let mut sf = States::zero(&gpu);
        sf.state.copy_from_host(&d2h(&sc.state, ST)).unwrap();
        sf.cs.copy_from_host(&d2h(&sc.cs, CS)).unwrap();
        let warm_max = max_abs(&d2h(&sc.state, ST));
        println!("GDN-CORE layer={l} warmed {WARM} steps: |state| max {warm_max:.4}");
        assert!(warm_max > 1e-2, "layer {l}: warmed state is ~zero");

        let mut prev_fused: Option<Vec<f32>> = None;
        let mut worst = (0f32, 0f32); // (state abs, out rel)
        for t in 0..STEPS {
            inp.x.copy_from_host(&new_x(&mut rng)).unwrap();
            inproj(&w, &inp);
            gpu.sync();
            let state_in = d2h(&sf.state, ST);
            let cs_in = d2h(&sf.cs, CS);
            chain(&w, &inp, &sc, &c, &out_c);
            assert_eq!(fused_raw(&w, &inp, sf.state.as_mut_ptr(), sf.cs.as_ptr(), sf.csn.as_mut_ptr(), out_f.as_mut_ptr(),
                o_s.as_mut_ptr(), part_s.as_mut_ptr(), GDN_CORE_DECODE_SHAPE), 0, "layer {l} step {t}: fused rc");
            gpu.sync();
            let (out_want, out_got) = (d2h(&out_c, HIDDEN), d2h(&out_f, HIDDEN));
            let (st_want, st_got) = (d2h(&sc.state, ST), d2h(&sf.state, ST));
            let (cs_want, cs_got) = (d2h(&sc.csn, CS), d2h(&sf.csn, CS));
            assert!(out_got.iter().chain(&st_got).all(|v| v.is_finite()), "layer {l} step {t}: non-finite fused output");
            assert_eq!(bits(&cs_got), bits(&cs_want), "layer {l} step {t}: conv_state_new differs from the chain");
            let st_d = max_abs_diff(&st_got, &st_want);
            let mx = max_abs(&out_want);
            let out_d = max_abs_diff(&out_got, &out_want);
            let st_step = max_abs_diff(&st_want, &state_in);
            println!("GDN-CORE layer={l} step={t} state_max_abs={st_d:.3e} (step change {st_step:.3e}, |state| max {:.4}) out_max_abs={out_d:.3e} max_ref={mx:.3e} rel={:.3e}",
                max_abs(&st_want), out_d / mx);
            worst = (worst.0.max(st_d), worst.1.max(out_d / mx));
            assert!(mx > 0.0, "layer {l} step {t}: chain output is all zero");
            assert!(st_d <= 1e-5, "layer {l} step {t}: state differs from the chain: {st_d}");
            assert!(out_d <= 1e-4 * mx, "layer {l} step {t}: out differs from the chain: {out_d} vs max {mx}");
            // Control: the step moves the state far beyond the state bound.
            assert!(st_step > 1e-3, "layer {l} step {t}: control: the step barely changes the state ({st_step})");
            // Control: the previous step's fused out against this step's chain out is far off.
            if let Some(p) = &prev_fused {
                let d = max_abs_diff(p, &out_want);
                assert!(d > 1e-2 * mx, "layer {l} step {t}: control: another step gives the same out ({d})");
            }
            // A second fused call on the same inputs and states is bit-identical.
            let st_after = d2h(&sf.state, ST);
            sf.state.copy_from_host(&state_in).unwrap();
            sf.cs.copy_from_host(&cs_in).unwrap();
            assert_eq!(fused_raw(&w, &inp, sf.state.as_mut_ptr(), sf.cs.as_ptr(), sf.csn.as_mut_ptr(), out_f.as_mut_ptr(),
                o_s.as_mut_ptr(), part_s.as_mut_ptr(), GDN_CORE_DECODE_SHAPE), 0);
            gpu.sync();
            assert_eq!(bits(&d2h(&out_f, HIDDEN)), bits(&out_got), "layer {l} step {t}: second fused call out not bit-identical");
            assert_eq!(bits(&d2h(&sf.state, ST)), bits(&st_after), "layer {l} step {t}: second fused call state not bit-identical");
            assert_eq!(bits(&d2h(&sf.csn, CS)), bits(&cs_got), "layer {l} step {t}: second fused call conv state not bit-identical");
            prev_fused = Some(out_got);
            sc.swap();
            sf.swap();
        }
        println!("GDN-CORE layer={l} {STEPS} steps: worst state_max_abs={:.3e} worst out rel={:.3e}", worst.0, worst.1);

        // Bad arguments: -4, nothing launched (the state must stay untouched).
        let st0 = d2h(&sf.state, ST);
        let sh = GDN_CORE_DECODE_SHAPE;
        let run = |state: *mut f32, cs: *const f32, csn: *mut f32, out: *mut f32, o: *mut f32, part: *mut f32, shape| {
            fused_raw(&w, &inp, state, cs, csn, out, o, part, shape)
        };
        let (s_p, cs_p, csn_p, out_p, o_p, part_p) =
            (sf.state.as_mut_ptr(), sf.cs.as_ptr(), sf.csn.as_mut_ptr(), out_f.as_mut_ptr(), o_s.as_mut_ptr(), part_s.as_mut_ptr());
        assert_eq!(run(s_p, cs_p, csn_p, out_p, o_p, part_p, (8, sh.1, sh.2, sh.3)), -4);
        assert_eq!(run(s_p, cs_p, csn_p, out_p, o_p, part_p, (sh.0, 16, sh.2, sh.3)), -4);
        assert_eq!(run(s_p, cs_p, csn_p, out_p, o_p, part_p, (sh.0, sh.1, 64, sh.3)), -4);
        assert_eq!(run(s_p, cs_p, csn_p, out_p, o_p, part_p, (sh.0, sh.1, sh.2, 4096)), -4);
        assert_eq!(run(std::ptr::null_mut(), cs_p, csn_p, out_p, o_p, part_p, sh), -4);
        assert_eq!(run(s_p, cs_p, csn_p, out_p, unsafe { o_p.add(1) }, part_p, sh), -4);
        assert_eq!(run(s_p, cs_p, cs_p as *mut f32, out_p, o_p, part_p, sh), -4); // conv state in place
        assert_eq!(run(s_p, cs_p, csn_p, out_p, o_p, o_p, sh), -4); // scratch overlap
        assert_eq!(run(s_p, cs_p, csn_p, inp.qkv.as_ptr() as *mut f32, o_p, part_p, sh), -4); // out over an input
        gpu.sync();
        assert_eq!(bits(&d2h(&sf.state, ST)), bits(&st0), "layer {l}: a refused call changed the state");
    }
    println!("*** PASS (qwen4moe gdn core decode) ***");
}
