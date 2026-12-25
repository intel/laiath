// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode hc mix steps A-E kernel (`laiath_qwen4moe_hc_mix_decode`,
//! sycl/esimd_qwen4moe_hc_mix_decode.cpp) against the two-call chain it replaces in forward/qwen4moe.rs
//! (shared `laiath_esimd_hc_combine_norm` + `laiath_qwen4moe_hc_bcde_decode`), at the one supported shape
//! (hc 4, hidden 2048, low_rank 256).
//!
//! Real hc weights of the GGUF named by `LAIATH_Q4M_GGUF` (first shard; Q8_0 widened to BF16 as the engine
//! loads them): hc_attn and hc_ffn of two layers (4 weight sets with their hc norms) plus the head
//! (`output_hc_{down,up}`, `output_hc_norm`). The chain and the kernel each run their own residual and inject
//! ping-pong through 14 consecutive mixes in decode order: INIT + inject, COMBINE + inject, the PLE pattern
//! (shared COMBINE with gamma null on both residuals, then NORM_ONLY + inject), more COMBINE + inject over the
//! rotating sets, and the head COMBINE without inject. Every mix compares mixed, res and inj_out (inject
//! mixes) to the chain. Controls: the residual changes every mix by far more than the res bound, and the
//! kernel's mixed of mix t against the chain's mixed of mix t + 1 is far off (comparisons are not vacuous).
//! Then the -4 argument contract (shape, mode, null, alignment, overlapping ranges, eps).
//! `qwen4moe_hc_mix_decode_q8_matches_bf16`: the Q8_0 SOA symbol against the bf16 symbol on the widening of the
//! same Q8_0 bytes, same plan, bit-identical mixed / res / inj_out, plus its -4 contract.
//! `qwen4moe_hc_mix_decode_q8_mrow`: the q8 symbol with m = 2..5 rows (task item K-M5) against m = 1 calls on
//! each row (bit-identical) and against the BF16 prefill chain at n = m rows (K1b widen + hc_combine_norm + BF16
//! GEMM down / up + hc_lowrank_act + hc_pre, as forward/qwen4moe_prefill.rs `hc_a` + `hc_bcde`) within the
//! decode test's tolerances; plus its -4 row-count contract and a timing line (M-row call vs widen + chain).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_hc_mix_decode_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::bf16w::laiath_bf16w_gemm_f32io;
use laiath_kernels::hc_mix::{
    laiath_esimd_hc_combine_norm, laiath_esimd_hc_lowrank_act, laiath_esimd_hc_pre, HC_MODE_COMBINE, HC_MODE_INIT,
    HC_MODE_NORM_ONLY,
};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_hc_bcde_decode, laiath_qwen4moe_hc_mix_decode, laiath_qwen4moe_hc_mix_decode_q8_m as laiath_qwen4moe_hc_mix_decode_q8,
    laiath_qwen4moe_hc_q8_widen_bf16, HC_MIX_DECODE_Q8_M_MAX, HC_MIX_DECODE_SCRATCH, HC_MIX_DECODE_SHAPE,
};
use laiath_model::gguf::GgufFile;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const LOW_RANK: usize = 256;
const WIDE: usize = HC * HIDDEN;
const Q8_BLK: usize = 34;
const DT_F32: u32 = 0;
const DT_Q8_0: u32 = 8;

/// The tests of this file share the one process-wide GPU device (dropping it shuts the GPU down): run them one at a time.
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

fn d2h(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}

fn read_raw(gguf: &GgufFile, name: &str, dtype: u32, dims: &[u64], nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    assert_eq!(t.dims, dims, "{name}: dims {:?} != {dims:?}", t.dims);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

fn f16_to_f32(h: u16) -> f32 { half::f16::from_bits(h).to_f32() }

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// Q8_0 rows -> BF16 (d * q in f32, then RNE), as weights_qwen4moe.rs `q8_0_rows_to_bf16`.
fn q8_0_to_bf16(b: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(b.len() / Q8_BLK * 32);
    for blk in b.chunks_exact(Q8_BLK) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..] {
            out.push(bf16_bits(d * (q as i8) as f32));
        }
    }
    out
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

struct WSet {
    name: String,
    gamma: DeviceBuffer<f32>,
    w_down: DeviceBuffer<u16>,
    w_up: DeviceBuffer<u16>,
    w_inject: Option<DeviceBuffer<u16>>,
}

fn load_set(gguf: &GgufFile, gpu: &GpuDevice, l: usize, g: &str) -> WSet {
    let rb = WIDE / 32 * Q8_BLK;
    let di = read_raw(gguf, &format!("blk.{l}.{g}_down_inject.weight"), DT_Q8_0, &[WIDE as u64, (LOW_RANK + HC) as u64],
        (LOW_RANK + HC) * rb);
    let up = read_raw(gguf, &format!("blk.{l}.{g}_up.weight"), DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
        WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, &format!("blk.{l}.{g}_norm.weight"), DT_F32, &[WIDE as u64], WIDE * 4);
    WSet {
        name: format!("blk.{l}.{g}"),
        gamma: upload(gpu, &f32s(&gm)),
        w_down: upload(gpu, &q8_0_to_bf16(&di[..LOW_RANK * rb])),
        w_up: upload(gpu, &q8_0_to_bf16(&up)),
        w_inject: Some(upload(gpu, &q8_0_to_bf16(&di[LOW_RANK * rb..]))),
    }
}

fn load_head(gguf: &GgufFile, gpu: &GpuDevice) -> WSet {
    let dn = read_raw(gguf, "output_hc_down.weight", DT_Q8_0, &[WIDE as u64, LOW_RANK as u64], LOW_RANK * (WIDE / 32) * Q8_BLK);
    let up = read_raw(gguf, "output_hc_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64], WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, "output_hc_norm.weight", DT_F32, &[WIDE as u64], WIDE * 4);
    WSet {
        name: "output_hc".into(),
        gamma: upload(gpu, &f32s(&gm)),
        w_down: upload(gpu, &q8_0_to_bf16(&dn)),
        w_up: upload(gpu, &q8_0_to_bf16(&up)),
        w_inject: None,
    }
}

/// One residual stream state: res + inject ping-pong + output.
struct State {
    res: DeviceBuffer<f32>,
    inj: [DeviceBuffer<f32>; 2],
    mixed: DeviceBuffer<f32>,
}

impl State {
    fn new(gpu: &GpuDevice) -> Self {
        let z = vec![0f32; HC];
        State {
            res: upload(gpu, &vec![0f32; WIDE]),
            inj: [upload(gpu, &z), upload(gpu, &z)],
            mixed: upload(gpu, &vec![0f32; HIDDEN]),
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())) }
fn max_abs(a: &[f32]) -> f32 { a.iter().fold(0f32, |m, v| m.max(v.abs())) }

#[derive(Clone, Copy, PartialEq)]
enum Step {
    Mix(i32),
    /// The PLE layer's first hc_a: shared COMBINE with gamma null, no norm, no inject (on both states).
    PleCombine,
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_decode_matches_chain() {
    assert_eq!(HC_MIX_DECODE_SHAPE, (HC, HIDDEN, LOW_RANK));
    assert_eq!(HC_MIX_DECODE_SCRATCH, LOW_RANK + HC);
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    // Block 3 and the last block whose hc weights are Q8_0 (the engine's hc widening; a trailing MTP block
    // may carry other types and is not a decode layer).
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let layers = [3usize, last];
    let mut sets = Vec::new();
    for &l in &layers {
        sets.push(load_set(&gguf, &gpu, l, "hc_attn"));
        sets.push(load_set(&gguf, &gpu, l, "hc_ffn"));
    }
    let head = load_head(&gguf, &gpu);
    println!("eps {eps}, n_layers {n_layers}, sets {:?} + {}", sets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), head.name);

    let (c, f) = (State::new(&gpu), State::new(&gpu));
    let xn = upload(&gpu, &vec![0f32; WIDE]);
    let lo = upload(&gpu, &vec![0f32; LOW_RANK]);
    let sc = upload(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]);
    let bo = upload(&gpu, &vec![0f32; HIDDEN]);

    // Decode order: layer 0 INIT, layer mixes, the PLE pattern, more mixes, head.
    let mut plan: Vec<Step> = vec![Step::Mix(HC_MODE_INIT)];
    plan.extend([Step::Mix(HC_MODE_COMBINE); 5]);
    plan.extend([Step::PleCombine, Step::Mix(HC_MODE_NORM_ONLY)]);
    plan.extend([Step::Mix(HC_MODE_COMBINE); 6]);
    let head_step = plan.len();
    plan.push(Step::Mix(HC_MODE_COMBINE)); // head, no inject

    let mut rng = Rng::new(20261207);
    let mut p = 0usize;
    let mut n_mix = 0usize;
    let mut prev_res: Vec<f32> = vec![0f32; WIDE];
    let mut prev_mixed_f: Option<Vec<f32>> = None;
    let (mut worst_m, mut worst_r, mut worst_i) = (0f32, 0f32, 0f32);
    for (t, &step) in plan.iter().enumerate() {
        // block_out: embedding proxy N(0,1) at INIT, sublayer output proxy N(0,1) * 0.5 afterwards.
        let scale = if t == 0 { 1.0 } else { 0.5 };
        let bo_h: Vec<f32> = (0..HIDDEN).map(|_| rng.normal() * scale).collect();
        bo.copy_from_host(&bo_h).unwrap();
        if step == Step::PleCombine {
            for st in [&c, &f] {
                let rc = unsafe {
                    laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, st.res.as_mut_ptr(), bo.as_ptr(), st.inj[p].as_ptr(),
                        std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
                        std::ptr::null_mut(), 1, HC as i32, HIDDEN as i32, eps)
                };
                assert_eq!(rc, 0, "ple combine rc={rc}");
            }
            gpu.sync();
            continue;
        }
        let Step::Mix(mode) = step else { unreachable!() };
        let w = if t == head_step { &head } else { &sets[n_mix % sets.len()] };
        let inj = w.w_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        let bo_p = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() };
        let inj_out = |st: &State| if inj.is_null() { std::ptr::null_mut() } else { st.inj[1 - p].as_mut_ptr() };
        unsafe {
            let rc = laiath_esimd_hc_combine_norm(mode, c.res.as_mut_ptr(), bo_p, c.inj[p].as_ptr(), w.gamma.as_ptr(), inj,
                xn.as_mut_ptr(), std::ptr::null_mut(), inj_out(&c), 1, HC as i32, HIDDEN as i32, eps);
            assert_eq!(rc, 0, "chain combine_norm rc={rc}");
            let rc = laiath_qwen4moe_hc_bcde_decode(xn.as_ptr(), w.w_down.as_ptr(), w.w_up.as_ptr(), lo.as_mut_ptr(),
                c.mixed.as_mut_ptr(), HC as i32, HIDDEN as i32, LOW_RANK as i32);
            assert_eq!(rc, 0, "chain hc_bcde rc={rc}");
            let rc = laiath_qwen4moe_hc_mix_decode(mode, f.res.as_mut_ptr(), bo_p, f.inj[p].as_ptr(), w.gamma.as_ptr(),
                inj, w.w_down.as_ptr(), w.w_up.as_ptr(), sc.as_mut_ptr(), f.mixed.as_mut_ptr(), inj_out(&f),
                HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
            assert_eq!(rc, 0, "hc_mix_decode rc={rc}");
        }
        gpu.sync();
        let (mc, mf) = (d2h(&c.mixed, HIDDEN), d2h(&f.mixed, HIDDEN));
        let (rc_, rf) = (d2h(&c.res, WIDE), d2h(&f.res, WIDE));
        assert!(mf.iter().chain(&rf).all(|v| v.is_finite()), "mix {t}: non-finite kernel output");
        let (dm, dr) = (max_abs_diff(&mf, &mc), max_abs_diff(&rf, &rc_));
        let (sm, sr) = (max_abs(&mc), max_abs(&rc_));
        let mut di = 0f32;
        let mut inj_txt = String::from("-");
        if !inj.is_null() {
            let (ic, if_) = (d2h(&c.inj[1 - p], HC), d2h(&f.inj[1 - p], HC));
            di = max_abs_diff(&if_, &ic);
            inj_txt = format!("{ic:?} d={di:.3e}");
            assert!(di <= 1e-4 * max_abs(&ic).max(1.0), "mix {t} ({}): inj_out {if_:?} vs chain {ic:?}", w.name);
            worst_i = worst_i.max(di);
            p = 1 - p;
        }
        let res_move = max_abs_diff(&rc_, &prev_res);
        println!("mix {t:2} mode {mode} {:13} mixed max {sm:.3} d={dm:.3e} | res max {sr:.3} d={dr:.3e} moved {res_move:.3e} | inj {inj_txt}",
            w.name);
        assert!(dm <= 1e-3 * sm, "mix {t} ({}): mixed differs by {dm} (max |mixed| {sm})", w.name);
        assert!(dr <= 1e-5 * sr.max(1.0), "mix {t} ({}): res differs by {dr} (max |res| {sr})", w.name);
        if mode != HC_MODE_NORM_ONLY {
            assert!(res_move > 1e3 * 1e-5 * sr.max(1.0), "mix {t}: res did not move ({res_move}), control vacuous");
        }
        // Control: the previous kernel output is far from this chain output.
        if let Some(pm) = prev_mixed_f.as_ref() {
            let dctl = max_abs_diff(pm, &mc);
            assert!(dctl > 100.0 * 1e-3 * sm, "mix {t}: control too close ({dctl})");
        }
        worst_m = worst_m.max(dm / sm);
        worst_r = worst_r.max(dr / sr.max(1.0));
        prev_res = rc_;
        prev_mixed_f = Some(mf);
        n_mix += 1;
    }
    assert!(n_mix >= 8);
    println!("HC-MIX worst: mixed rel-to-max {worst_m:.3e}, res rel-to-max {worst_r:.3e}, inj_out abs {worst_i:.3e} over {n_mix} mixes");

    // Bad arguments: -4, no launch.
    let w = &sets[0];
    let wi = w.w_inject.as_ref().unwrap();
    let call = |mode: i32, res: *mut f32, bo_p: *const f32, ip: *const f32, inj: *const u16, scr: *mut f32,
                mixed: *mut f32, io: *mut f32, hc: i32, hidden: i32, lr: i32, e: f32| unsafe {
        laiath_qwen4moe_hc_mix_decode(mode, res, bo_p, ip, w.gamma.as_ptr(), inj, w.w_down.as_ptr(), w.w_up.as_ptr(),
            scr, mixed, io, hc, hidden, lr, e)
    };
    let (r, b, ip, s, m, io) = (f.res.as_mut_ptr(), bo.as_ptr(), f.inj[0].as_ptr(), sc.as_mut_ptr(), f.mixed.as_mut_ptr(),
        f.inj[1].as_mut_ptr());
    let ok = |hc, hidden, lr| call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, m, io, hc, hidden, lr, eps);
    assert_eq!(ok(2, HIDDEN as i32, LOW_RANK as i32), -4);
    assert_eq!(ok(HC as i32, 1024, LOW_RANK as i32), -4);
    assert_eq!(ok(HC as i32, HIDDEN as i32, 128), -4);
    let (h4, hd, lr) = (HC as i32, HIDDEN as i32, LOW_RANK as i32);
    let np = std::ptr::null_mut::<f32>();
    assert_eq!(call(3, r, b, ip, wi.as_ptr(), s, m, io, h4, hd, lr, eps), -4, "mode 3");
    assert_eq!(call(HC_MODE_COMBINE, np, b, ip, wi.as_ptr(), s, m, io, h4, hd, lr, eps), -4, "null res");
    assert_eq!(call(HC_MODE_COMBINE, r, std::ptr::null(), ip, wi.as_ptr(), s, m, io, h4, hd, lr, eps), -4, "null block_out");
    assert_eq!(call(HC_MODE_COMBINE, r, b, std::ptr::null(), wi.as_ptr(), s, m, io, h4, hd, lr, eps), -4, "null inj_prev");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, m, np, h4, hd, lr, eps), -4, "inject without inj_out");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), np, m, io, h4, hd, lr, eps), -4, "null scratch");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, np, io, h4, hd, lr, eps), -4, "null mixed");
    assert_eq!(call(HC_MODE_COMBINE, unsafe { r.add(1) }, b, ip, wi.as_ptr(), s, m, io, h4, hd, lr, eps), -4, "misaligned res");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), unsafe { s.add(1) }, m, io, h4, hd, lr, eps), -4, "misaligned scratch");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, unsafe { m.add(1) }, io, h4, hd, lr, eps), -4, "misaligned mixed");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, m, f.inj[0].as_mut_ptr(), h4, hd, lr, eps), -4, "inj_out == inj_prev");
    assert_eq!(call(HC_MODE_COMBINE, r, bo.as_ptr(), ip, wi.as_ptr(), s, bo.as_mut_ptr(), io, h4, hd, lr, eps), -4, "mixed == block_out");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), unsafe { r.add(WIDE - 4) }, m, io, h4, hd, lr, eps), -4,
        "scratch overlaps res");
    assert_eq!(call(HC_MODE_COMBINE, r, b, ip, wi.as_ptr(), s, m, io, h4, hd, lr, 0.0), -4, "eps 0");
    // The NORM_ONLY / INIT relaxations: block_out may be null in NORM_ONLY, inj_prev null outside COMBINE
    // (valid calls, they launch; checked only for rc == 0).
    assert_eq!(call(HC_MODE_NORM_ONLY, r, std::ptr::null(), std::ptr::null(), wi.as_ptr(), s, m, io, h4, hd, lr, eps), 0);
    assert_eq!(call(HC_MODE_INIT, r, b, std::ptr::null(), wi.as_ptr(), s, m, io, h4, hd, lr, eps), 0);
    gpu.sync();
    println!("*** PASS (qwen4moe hc_mix_decode vs chain) ***");
}

// ---------------------------------------------------------------------------
// Q8_0 SOA variant (`laiath_qwen4moe_hc_mix_decode_q8`) against the bf16 symbol on the loader widening of the
// same Q8_0 bytes: the real GGUF hc tensors, split to SOA exactly like weights.rs `split_q8_to_soa`
// (fp16 scale array [rows, n_in / 32] + int8 value array [rows, n_in]), the same 14-mix decode plan (INIT,
// COMBINE, the PLE NORM_ONLY pattern, the head COMBINE without inject). mixed, res and inj_out must be
// BIT-IDENTICAL every mix. Then the q8 -4 contract (one inject array null, misaligned scale / value arrays).
// ---------------------------------------------------------------------------

/// weights.rs `split_q8_to_soa`: AOS Q8_0 blocks -> (fp16 scales, int8 values).
fn split_q8_to_soa(packed: &[u8]) -> (Vec<u16>, Vec<i8>) {
    let n_blocks = packed.len() / Q8_BLK;
    let mut scales = Vec::with_capacity(n_blocks);
    let mut values = Vec::with_capacity(n_blocks * 32);
    for blk in packed.chunks_exact(Q8_BLK) {
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        values.extend(blk[2..].iter().map(|&q| q as i8));
    }
    (scales, values)
}

struct Soa {
    d: DeviceBuffer<u16>,
    q: DeviceBuffer<i8>,
}

fn upload_soa(gpu: &GpuDevice, packed: &[u8]) -> Soa {
    let (d, q) = split_q8_to_soa(packed);
    Soa { d: upload(gpu, &d), q: upload(gpu, &q) }
}

/// One hc weight set in both layouts: the bf16 widening (`WSet`) and the Q8_0 SOA split of the same bytes.
struct Q8Set {
    bf: WSet,
    down: Soa,
    up: Soa,
    inject: Option<Soa>,
}

fn load_set_q8(gguf: &GgufFile, gpu: &GpuDevice, l: usize, g: &str) -> Q8Set {
    let rb = WIDE / 32 * Q8_BLK;
    let di = read_raw(gguf, &format!("blk.{l}.{g}_down_inject.weight"), DT_Q8_0, &[WIDE as u64, (LOW_RANK + HC) as u64],
        (LOW_RANK + HC) * rb);
    let up = read_raw(gguf, &format!("blk.{l}.{g}_up.weight"), DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
        WIDE * (LOW_RANK / 32) * Q8_BLK);
    Q8Set {
        bf: load_set(gguf, gpu, l, g),
        down: upload_soa(gpu, &di[..LOW_RANK * rb]),
        up: upload_soa(gpu, &up),
        inject: Some(upload_soa(gpu, &di[LOW_RANK * rb..])),
    }
}

fn load_head_q8(gguf: &GgufFile, gpu: &GpuDevice) -> Q8Set {
    let dn = read_raw(gguf, "output_hc_down.weight", DT_Q8_0, &[WIDE as u64, LOW_RANK as u64], LOW_RANK * (WIDE / 32) * Q8_BLK);
    let up = read_raw(gguf, "output_hc_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64], WIDE * (LOW_RANK / 32) * Q8_BLK);
    Q8Set { bf: load_head(gguf, gpu), down: upload_soa(gpu, &dn), up: upload_soa(gpu, &up), inject: None }
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn n_bit_diff(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_decode_q8_matches_bf16() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let layers = [3usize, last];
    let mut sets = Vec::new();
    for &l in &layers {
        sets.push(load_set_q8(&gguf, &gpu, l, "hc_attn"));
        sets.push(load_set_q8(&gguf, &gpu, l, "hc_ffn"));
    }
    let head = load_head_q8(&gguf, &gpu);
    println!("eps {eps}, n_layers {n_layers}, sets {:?} + {}", sets.iter().map(|s| s.bf.name.as_str()).collect::<Vec<_>>(),
        head.bf.name);

    // b: bf16 symbol on the widened weights, q: q8 symbol on the SOA split; each its own residual + inject state.
    // f: q8 symbol forced onto its two-launch fallback (phase0 + phase1): `mixed` 8 B but not 16 B aligned takes
    // that path (the fused path needs a 16 B aligned mixed), so the fallback's Q8_0 loads are proven too.
    let (b, q, f) = (State::new(&gpu), State::new(&gpu), State::new(&gpu));
    let mixed_f = upload(&gpu, &vec![0f32; HIDDEN + 4]);
    assert_eq!(mixed_f.as_ptr() as usize % 16, 0, "device alloc not 16 B aligned: fallback offset would not hold");
    let mixed_f_ptr = unsafe { mixed_f.as_mut_ptr().add(2) }; // 8 B offset
    let sc_b = upload(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]);
    let sc_q = upload(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]);
    let sc_f = upload(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]);
    let bo = upload(&gpu, &vec![0f32; HIDDEN]);

    let mut plan: Vec<Step> = vec![Step::Mix(HC_MODE_INIT)];
    plan.extend([Step::Mix(HC_MODE_COMBINE); 5]);
    plan.extend([Step::PleCombine, Step::Mix(HC_MODE_NORM_ONLY)]);
    plan.extend([Step::Mix(HC_MODE_COMBINE); 6]);
    let head_step = plan.len();
    plan.push(Step::Mix(HC_MODE_COMBINE)); // head, no inject

    let mut rng = Rng::new(20261208);
    let mut p = 0usize;
    let mut n_mix = 0usize;
    let mut n_inj = 0usize;
    let mut prev_res: Vec<f32> = vec![0f32; WIDE];
    for (t, &step) in plan.iter().enumerate() {
        let scale = if t == 0 { 1.0 } else { 0.5 };
        let bo_h: Vec<f32> = (0..HIDDEN).map(|_| rng.normal() * scale).collect();
        bo.copy_from_host(&bo_h).unwrap();
        if step == Step::PleCombine {
            for st in [&b, &q, &f] {
                let rc = unsafe {
                    laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, st.res.as_mut_ptr(), bo.as_ptr(), st.inj[p].as_ptr(),
                        std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
                        std::ptr::null_mut(), 1, HC as i32, HIDDEN as i32, eps)
                };
                assert_eq!(rc, 0, "ple combine rc={rc}");
            }
            gpu.sync();
            continue;
        }
        let Step::Mix(mode) = step else { unreachable!() };
        let w = if t == head_step { &head } else { &sets[n_mix % sets.len()] };
        let inj_bf = w.bf.w_inject.as_ref().map_or(std::ptr::null(), |x| x.as_ptr());
        let (inj_d, inj_q) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
        let has_inj = !inj_bf.is_null();
        let bo_p = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() };
        let inj_out = |st: &State| if has_inj { st.inj[1 - p].as_mut_ptr() } else { std::ptr::null_mut() };
        unsafe {
            let rc = laiath_qwen4moe_hc_mix_decode(mode, b.res.as_mut_ptr(), bo_p, b.inj[p].as_ptr(), w.bf.gamma.as_ptr(),
                inj_bf, w.bf.w_down.as_ptr(), w.bf.w_up.as_ptr(), sc_b.as_mut_ptr(), b.mixed.as_mut_ptr(), inj_out(&b),
                HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
            assert_eq!(rc, 0, "hc_mix_decode (bf16) rc={rc}");
            let rc = laiath_qwen4moe_hc_mix_decode_q8(mode, q.res.as_mut_ptr(), bo_p, q.inj[p].as_ptr(), w.bf.gamma.as_ptr(),
                inj_d, inj_q, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
                sc_q.as_mut_ptr(), q.mixed.as_mut_ptr(), inj_out(&q), 1, HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
            assert_eq!(rc, 0, "hc_mix_decode_q8 rc={rc}");
            let rc = laiath_qwen4moe_hc_mix_decode_q8(mode, f.res.as_mut_ptr(), bo_p, f.inj[p].as_ptr(), w.bf.gamma.as_ptr(),
                inj_d, inj_q, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
                sc_f.as_mut_ptr(), mixed_f_ptr, inj_out(&f), 1, HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
            assert_eq!(rc, 0, "hc_mix_decode_q8 (two-launch fallback) rc={rc}");
        }
        gpu.sync();
        let (mb, mq) = (d2h(&b.mixed, HIDDEN), d2h(&q.mixed, HIDDEN));
        let (rb, rq) = (d2h(&b.res, WIDE), d2h(&q.res, WIDE));
        let mf_all = d2h(&mixed_f, HIDDEN + 4);
        let (mf, rf) = (mf_all[2..2 + HIDDEN].to_vec(), d2h(&f.res, WIDE));
        assert!(mf_all[..2].iter().chain(&mf_all[2 + HIDDEN..]).all(|v| *v == 0.0), "mix {t}: fallback wrote outside mixed");
        // Path engagement: only phase0 writes the rinv tail of scratch (the fused launch never does), so q (fused)
        // must keep its zero tail and f (fallback) must have a written one.
        let (tq, tf) = (d2h(&sc_q, HC_MIX_DECODE_SCRATCH), d2h(&sc_f, HC_MIX_DECODE_SCRATCH));
        assert!(tq[LOW_RANK..].iter().all(|v| *v == 0.0), "mix {t}: q8 call did not take the fused path");
        assert!(tf[LOW_RANK..].iter().all(|v| *v > 0.0), "mix {t}: q8 call with 8 B mixed did not take the fallback");
        assert_eq!(bits(&mf), bits(&mb), "mix {t} ({}): fallback mixed not bit-identical", w.bf.name);
        assert_eq!(bits(&rf), bits(&rb), "mix {t} ({}): fallback res not bit-identical", w.bf.name);
        if has_inj {
            let (ib, iff) = (d2h(&b.inj[1 - p], HC), d2h(&f.inj[1 - p], HC));
            assert_eq!(bits(&iff), bits(&ib), "mix {t} ({}): fallback inj_out {iff:?} vs bf16 {ib:?}", w.bf.name);
        }
        assert!(mq.iter().chain(&rq).all(|v| v.is_finite()), "mix {t}: non-finite q8 output");
        assert!(mb.iter().any(|v| *v != 0.0), "mix {t}: mixed all zero, comparison vacuous");
        let mut inj_txt = String::from("-");
        if has_inj {
            let (ib, iq) = (d2h(&b.inj[1 - p], HC), d2h(&q.inj[1 - p], HC));
            inj_txt = format!("{ib:?} bitdiff={}", n_bit_diff(&ib, &iq));
            assert_eq!(bits(&iq), bits(&ib), "mix {t} ({}): inj_out q8 {iq:?} vs bf16 {ib:?}", w.bf.name);
            n_inj += 1;
            p = 1 - p;
        }
        let res_move = max_abs_diff(&rb, &prev_res);
        println!("mix {t:2} mode {mode} {:13} mixed max {:.3} bitdiff={} | res max {:.3} bitdiff={} moved {res_move:.3e} | inj {inj_txt}",
            w.bf.name, max_abs(&mb), n_bit_diff(&mb, &mq), max_abs(&rb), n_bit_diff(&rb, &rq));
        assert_eq!(bits(&mq), bits(&mb), "mix {t} ({}): mixed not bit-identical", w.bf.name);
        assert_eq!(bits(&rq), bits(&rb), "mix {t} ({}): res not bit-identical", w.bf.name);
        if mode != HC_MODE_NORM_ONLY {
            assert!(res_move > 0.0, "mix {t}: res did not move, control vacuous");
        }
        prev_res = rb;
        n_mix += 1;
    }
    assert!(n_mix >= 8 && n_inj >= 8);
    println!("HC-MIX-Q8: mixed, res, inj_out bit-identical to the bf16 symbol over {n_mix} mixes ({n_inj} with inject)");

    // Bad arguments: -4, no launch.
    let w = &sets[0];
    let wi = w.inject.as_ref().unwrap();
    let call = |mode: i32, res: *mut f32, wid: *const u16, wiq: *const i8, wdd: *const u16, wdq: *const i8,
                wud: *const u16, wuq: *const i8, io: *mut f32, hc: i32, e: f32| unsafe {
        laiath_qwen4moe_hc_mix_decode_q8(mode, res, bo.as_ptr(), q.inj[0].as_ptr(), w.bf.gamma.as_ptr(), wid, wiq, wdd, wdq,
            wud, wuq, sc_q.as_mut_ptr(), q.mixed.as_mut_ptr(), io, 1, hc, HIDDEN as i32, LOW_RANK as i32, e)
    };
    let (r, io) = (q.res.as_mut_ptr(), q.inj[1].as_mut_ptr());
    let (wid, wiq, wdd, wdq, wud, wuq) = (wi.d.as_ptr(), wi.q.as_ptr(), w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(),
        w.up.q.as_ptr());
    let (h4, c) = (HC as i32, HC_MODE_COMBINE);
    let nu = std::ptr::null::<u16>();
    let ni = std::ptr::null::<i8>();
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, wuq, io, 2, eps), -4, "hc 2");
    assert_eq!(call(3, r, wid, wiq, wdd, wdq, wud, wuq, io, h4, eps), -4, "mode 3");
    assert_eq!(call(c, r, nu, wiq, wdd, wdq, wud, wuq, io, h4, eps), -4, "w_inject_d null only");
    assert_eq!(call(c, r, wid, ni, wdd, wdq, wud, wuq, io, h4, eps), -4, "w_inject_q null only");
    assert_eq!(call(c, r, wid, wiq, nu, wdq, wud, wuq, io, h4, eps), -4, "null w_down_d");
    assert_eq!(call(c, r, wid, wiq, wdd, ni, wud, wuq, io, h4, eps), -4, "null w_down_q");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, nu, wuq, io, h4, eps), -4, "null w_up_d");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, ni, io, h4, eps), -4, "null w_up_q");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, wuq, std::ptr::null_mut(), h4, eps), -4, "inject without inj_out");
    assert_eq!(call(c, r, unsafe { wid.add(1) }, wiq, wdd, wdq, wud, wuq, io, h4, eps), -4, "misaligned w_inject_d");
    assert_eq!(call(c, r, wid, unsafe { wiq.add(1) }, wdd, wdq, wud, wuq, io, h4, eps), -4, "misaligned w_inject_q");
    assert_eq!(call(c, r, wid, wiq, unsafe { wdd.add(4) }, wdq, wud, wuq, io, h4, eps), -4, "misaligned w_down_d");
    assert_eq!(call(c, r, wid, wiq, wdd, unsafe { wdq.add(8) }, wud, wuq, io, h4, eps), -4, "misaligned w_down_q");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, unsafe { wud.add(2) }, wuq, io, h4, eps), -4, "misaligned w_up_d");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, unsafe { wuq.add(1) }, io, h4, eps), -4, "misaligned w_up_q");
    assert_eq!(call(c, unsafe { r.add(1) }, wid, wiq, wdd, wdq, wud, wuq, io, h4, eps), -4, "misaligned res");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, wuq, q.inj[0].as_mut_ptr(), h4, eps), -4, "inj_out == inj_prev");
    assert_eq!(call(c, r, wid, wiq, wdd, wdq, wud, wuq, io, h4, 0.0), -4, "eps 0");
    // Valid head call (both inject arrays null, inj_out ignored) launches.
    assert_eq!(call(c, r, nu, ni, wdd, wdq, wud, wuq, std::ptr::null_mut(), h4, eps), 0, "head call");
    gpu.sync();
    println!("*** PASS (qwen4moe hc_mix_decode_q8 bit-identical to bf16) ***");
}

// ---------------------------------------------------------------------------
// M-row q8 (`laiath_qwen4moe_hc_mix_decode_q8` with m = 2..5, task item K-M5). For each m: an m-row state run by
// the M-row call, m single-row states run by m = 1 calls on the same per-row inputs, and the BF16 prefill chain
// at n = m (the engine's verify hc path before K-M5: hc_combine_norm + BF16 GEMM down + hc_lowrank_act + BF16
// GEMM up + hc_pre on the loader widening, `hc_a` + `hc_bcde`, IQ_GEMM_GRAIN 256), through the same 15-step plan
// with independent random block_out per row. Rows must be BIT-IDENTICAL to the m = 1 calls; the chain is held to
// the decode test's bounds (mixed 1e-3 x max, res 1e-5 x max, inj_out 1e-4) and its worst error is printed.
// ---------------------------------------------------------------------------

const IQ_GEMM_GRAIN: i32 = 256;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_mix_decode_q8_mrow() {
    assert_eq!(HC_MIX_DECODE_Q8_M_MAX, 80);
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let mut sets = Vec::new();
    for &l in &[3usize, last] {
        sets.push(load_set_q8(&gguf, &gpu, l, "hc_attn"));
        sets.push(load_set_q8(&gguf, &gpu, l, "hc_ffn"));
    }
    let head = load_head_q8(&gguf, &gpu);
    let mut plan: Vec<Step> = vec![Step::Mix(HC_MODE_INIT)];
    plan.extend([Step::Mix(HC_MODE_COMBINE); 5]);
    plan.extend([Step::PleCombine, Step::Mix(HC_MODE_NORM_ONLY)]);
    plan.extend([Step::Mix(HC_MODE_COMBINE); 6]);
    let head_step = plan.len();
    plan.push(Step::Mix(HC_MODE_COMBINE));

    let zeros = |n: usize| upload(&gpu, &vec![0f32; n]);
    let np = std::ptr::null_mut::<f32>();
    let (mut worst_m, mut worst_r, mut worst_i) = (0f32, 0f32, 0f32);
    for m in 2..=5usize {
        // q: M-row call; rows[r]: m = 1 calls; c: BF16 prefill chain at n = m.
        let (q_res, q_inj, q_mixed, q_sc) = (zeros(m * WIDE), [zeros(m * HC), zeros(m * HC)], zeros(m * HIDDEN),
            zeros(m * HC_MIX_DECODE_SCRATCH));
        let rows: Vec<State> = (0..m).map(|_| State::new(&gpu)).collect();
        let row_sc = zeros(HC_MIX_DECODE_SCRATCH);
        let (c_res, c_inj, c_mixed) = (zeros(m * WIDE), [zeros(m * HC), zeros(m * HC)], zeros(m * HIDDEN));
        let (c_xn, c_lo, c_gate) = (zeros(m * WIDE), zeros(m * LOW_RANK), zeros(m * WIDE));
        let bo = zeros(m * HIDDEN);
        let mut rng = Rng::new(20261208 + m as u64);
        let mut p = 0usize;
        let mut n_mix = 0usize;
        for (t, &step) in plan.iter().enumerate() {
            let scale = if t == 0 { 1.0 } else { 0.5 };
            let bo_h: Vec<f32> = (0..m * HIDDEN).map(|_| rng.normal() * scale).collect();
            bo.copy_from_host(&bo_h).unwrap();
            if step == Step::PleCombine {
                unsafe {
                    for (res, inj) in [(&q_res, &q_inj[p]), (&c_res, &c_inj[p])] {
                        let rc = laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, res.as_mut_ptr(), bo.as_ptr(), inj.as_ptr(),
                            std::ptr::null(), std::ptr::null(), np, std::ptr::null_mut(), np, m as i32, HC as i32, HIDDEN as i32, eps);
                        assert_eq!(rc, 0, "ple combine rc={rc}");
                    }
                    for (r, st) in rows.iter().enumerate() {
                        let rc = laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, st.res.as_mut_ptr(), bo.as_ptr().add(r * HIDDEN),
                            st.inj[p].as_ptr(), std::ptr::null(), std::ptr::null(), np, std::ptr::null_mut(), np, 1, HC as i32, HIDDEN as i32, eps);
                        assert_eq!(rc, 0, "ple combine row rc={rc}");
                    }
                }
                gpu.sync();
                continue;
            }
            let Step::Mix(mode) = step else { unreachable!() };
            let w = if t == head_step { &head } else { &sets[n_mix % sets.len()] };
            let inj_bf = w.bf.w_inject.as_ref().map_or(std::ptr::null(), |x| x.as_ptr());
            let (inj_d, inj_q) = w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()));
            let has_inj = !inj_bf.is_null();
            let nm = mode == HC_MODE_NORM_ONLY;
            unsafe {
                let rc = laiath_qwen4moe_hc_mix_decode_q8(mode, q_res.as_mut_ptr(), if nm { std::ptr::null() } else { bo.as_ptr() },
                    q_inj[p].as_ptr(), w.bf.gamma.as_ptr(), inj_d, inj_q, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(),
                    w.up.q.as_ptr(), q_sc.as_mut_ptr(), q_mixed.as_mut_ptr(), if has_inj { q_inj[1 - p].as_mut_ptr() } else { np },
                    m as i32, HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
                assert_eq!(rc, 0, "M-row q8 m={m} rc={rc}");
                for (r, st) in rows.iter().enumerate() {
                    let rc = laiath_qwen4moe_hc_mix_decode_q8(mode, st.res.as_mut_ptr(),
                        if nm { std::ptr::null() } else { bo.as_ptr().add(r * HIDDEN) }, st.inj[p].as_ptr(), w.bf.gamma.as_ptr(),
                        inj_d, inj_q, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
                        row_sc.as_mut_ptr(), st.mixed.as_mut_ptr(), if has_inj { st.inj[1 - p].as_mut_ptr() } else { np },
                        1, HC as i32, HIDDEN as i32, LOW_RANK as i32, eps);
                    assert_eq!(rc, 0, "row q8 rc={rc}");
                }
                let rc = laiath_esimd_hc_combine_norm(mode, c_res.as_mut_ptr(), if nm { std::ptr::null() } else { bo.as_ptr() },
                    c_inj[p].as_ptr(), w.bf.gamma.as_ptr(), inj_bf, c_xn.as_mut_ptr(), std::ptr::null_mut(),
                    if has_inj { c_inj[1 - p].as_mut_ptr() } else { np }, m as i32, HC as i32, HIDDEN as i32, eps);
                assert_eq!(rc, 0, "chain combine_norm rc={rc}");
                let rc = laiath_bf16w_gemm_f32io(w.bf.w_down.as_ptr(), c_xn.as_ptr(), c_lo.as_mut_ptr(), m as i32,
                    LOW_RANK as i32, WIDE as i32, IQ_GEMM_GRAIN);
                assert_eq!(rc, 0, "chain gemm down rc={rc}");
                let rc = laiath_esimd_hc_lowrank_act(c_lo.as_mut_ptr(), std::ptr::null_mut(), (m * LOW_RANK) as i32, HC as i32);
                assert_eq!(rc, 0, "chain lowrank_act rc={rc}");
                let rc = laiath_bf16w_gemm_f32io(w.bf.w_up.as_ptr(), c_lo.as_ptr(), c_gate.as_mut_ptr(), m as i32,
                    WIDE as i32, LOW_RANK as i32, IQ_GEMM_GRAIN);
                assert_eq!(rc, 0, "chain gemm up rc={rc}");
                let rc = laiath_esimd_hc_pre(c_xn.as_ptr(), c_gate.as_ptr(), c_mixed.as_mut_ptr(), std::ptr::null_mut(),
                    m as i32, HC as i32, HIDDEN as i32);
                assert_eq!(rc, 0, "chain hc_pre rc={rc}");
            }
            gpu.sync();
            let (qm, qr) = (d2h(&q_mixed, m * HIDDEN), d2h(&q_res, m * WIDE));
            let qi = if has_inj { d2h(&q_inj[1 - p], m * HC) } else { Vec::new() };
            assert!(qm.iter().chain(&qr).all(|v| v.is_finite()), "m={m} mix {t}: non-finite");
            assert!(qm.iter().any(|v| *v != 0.0), "m={m} mix {t}: mixed all zero");
            for (r, st) in rows.iter().enumerate() {
                let (rm, rr) = (d2h(&st.mixed, HIDDEN), d2h(&st.res, WIDE));
                assert_eq!(bits(&qm[r * HIDDEN..(r + 1) * HIDDEN]), bits(&rm), "m={m} mix {t} row {r} ({}): mixed != m=1", w.bf.name);
                assert_eq!(bits(&qr[r * WIDE..(r + 1) * WIDE]), bits(&rr), "m={m} mix {t} row {r} ({}): res != m=1", w.bf.name);
                if has_inj {
                    let ri = d2h(&st.inj[1 - p], HC);
                    assert_eq!(bits(&qi[r * HC..(r + 1) * HC]), bits(&ri), "m={m} mix {t} row {r}: inj_out != m=1");
                }
            }
            // Control: rows have independent inputs, so the per-row comparison is not vacuous.
            assert_ne!(bits(&qm[..HIDDEN]), bits(&qm[HIDDEN..2 * HIDDEN]), "m={m} mix {t}: rows 0 and 1 equal");
            let (cm, cr) = (d2h(&c_mixed, m * HIDDEN), d2h(&c_res, m * WIDE));
            let (dm, dr) = (max_abs_diff(&qm, &cm), max_abs_diff(&qr, &cr));
            let (sm, sr) = (max_abs(&cm), max_abs(&cr));
            let mut di = 0f32;
            if has_inj {
                let ci = d2h(&c_inj[1 - p], m * HC);
                di = max_abs_diff(&qi, &ci);
                assert!(di <= 1e-4 * max_abs(&ci).max(1.0), "m={m} mix {t}: inj_out vs chain {di}");
                p = 1 - p;
            }
            println!("m={m} mix {t:2} mode {mode} {:13} rows==m1 | vs bf16 chain: mixed max {sm:.3} d={dm:.3e} rel={:.3e} | res d={dr:.3e} | inj d={di:.3e}",
                w.bf.name, dm / sm);
            assert!(dm <= 1e-3 * sm, "m={m} mix {t}: mixed vs chain {dm} (max {sm})");
            assert!(dr <= 1e-5 * sr.max(1.0), "m={m} mix {t}: res vs chain {dr} (max {sr})");
            worst_m = worst_m.max(dm / sm);
            worst_r = worst_r.max(dr / sr.max(1.0));
            worst_i = worst_i.max(di);
            n_mix += 1;
        }
        assert!(n_mix >= 8);
    }
    println!("HC-MIX-Q8-MROW: rows bit-identical to m=1 for m=2..5; vs BF16 prefill chain worst mixed rel-to-max {worst_m:.3e}, res {worst_r:.3e}, inj_out abs {worst_i:.3e}");

    // Row-count contract: m 0 / 81 / -1 -> -4; the written-range overlap check covers all m rows.
    let w = &sets[0];
    let wi = w.inject.as_ref().unwrap();
    let m5 = 5usize;
    let (res, inj0, inj1, mixed, sc, bo) = (zeros(m5 * WIDE), zeros(m5 * HC), zeros(m5 * HC), zeros(m5 * HIDDEN),
        zeros(m5 * HC_MIX_DECODE_SCRATCH), zeros(m5 * HIDDEN));
    let call = |m: i32, scr: *mut f32| unsafe {
        laiath_qwen4moe_hc_mix_decode_q8(HC_MODE_COMBINE, res.as_mut_ptr(), bo.as_ptr(), inj0.as_ptr(), w.bf.gamma.as_ptr(),
            wi.d.as_ptr(), wi.q.as_ptr(), w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
            scr, mixed.as_mut_ptr(), inj1.as_mut_ptr(), m, HC as i32, HIDDEN as i32, LOW_RANK as i32, eps)
    };
    assert_eq!(call(0, sc.as_mut_ptr()), -4, "m 0");
    assert_eq!(call(81, sc.as_mut_ptr()), -4, "m 81");
    assert_eq!(call(-1, sc.as_mut_ptr()), -4, "m -1");
    // Scratch placed at res row 4: disjoint from res rows 0..3 (m = 4 launches), overlapping at m = 5 (-4).
    let inside = unsafe { res.as_mut_ptr().add(4 * WIDE) };
    assert_eq!(call(5, inside), -4, "m=5 scratch overlapping res row 4");
    assert_eq!(call(4, inside), 0, "m=4 scratch after res rows 0..3");
    assert_eq!(call(5, sc.as_mut_ptr()), 0, "valid m=5 call");
    gpu.sync();

    // Timing (informational): one M-row call vs the pre-K-M5 verify hc path (3 K1b widens + the BF16 chain), m = 2.
    let m = 2usize;
    let wbuf = upload(&gpu, &vec![0u16; LOW_RANK * WIDE + HC * WIDE + WIDE * LOW_RANK]);
    let (xn, lo, gate) = (zeros(m * WIDE), zeros(m * LOW_RANK), zeros(m * WIDE));
    let iters = 200;
    for _ in 0..10 {
        assert_eq!(call(m as i32, sc.as_mut_ptr()), 0);
    }
    gpu.sync();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        assert_eq!(call(m as i32, sc.as_mut_ptr()), 0);
    }
    gpu.sync();
    let us_q = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let chain = || unsafe {
        let pd = wbuf.as_mut_ptr();
        let pi = wbuf.as_mut_ptr().add(LOW_RANK * WIDE);
        let pu = wbuf.as_mut_ptr().add(LOW_RANK * WIDE + HC * WIDE);
        assert_eq!(laiath_qwen4moe_hc_q8_widen_bf16(wi.d.as_ptr(), wi.q.as_ptr(), pi, HC as i32, WIDE as i32), 0);
        assert_eq!(laiath_qwen4moe_hc_q8_widen_bf16(w.down.d.as_ptr(), w.down.q.as_ptr(), pd, LOW_RANK as i32, WIDE as i32), 0);
        assert_eq!(laiath_qwen4moe_hc_q8_widen_bf16(w.up.d.as_ptr(), w.up.q.as_ptr(), pu, WIDE as i32, LOW_RANK as i32), 0);
        assert_eq!(laiath_esimd_hc_combine_norm(HC_MODE_COMBINE, res.as_mut_ptr(), bo.as_ptr(), inj0.as_ptr(), w.bf.gamma.as_ptr(),
            pi, xn.as_mut_ptr(), std::ptr::null_mut(), inj1.as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32, eps), 0);
        assert_eq!(laiath_bf16w_gemm_f32io(pd, xn.as_ptr(), lo.as_mut_ptr(), m as i32, LOW_RANK as i32, WIDE as i32, IQ_GEMM_GRAIN), 0);
        assert_eq!(laiath_esimd_hc_lowrank_act(lo.as_mut_ptr(), std::ptr::null_mut(), (m * LOW_RANK) as i32, HC as i32), 0);
        assert_eq!(laiath_bf16w_gemm_f32io(pu, lo.as_ptr(), gate.as_mut_ptr(), m as i32, WIDE as i32, LOW_RANK as i32, IQ_GEMM_GRAIN), 0);
        assert_eq!(laiath_esimd_hc_pre(xn.as_ptr(), gate.as_ptr(), mixed.as_mut_ptr(), std::ptr::null_mut(), m as i32, HC as i32,
            HIDDEN as i32), 0);
    };
    for _ in 0..10 {
        chain();
    }
    gpu.sync();
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        chain();
    }
    gpu.sync();
    let us_c = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("HC-MIX-Q8-MROW timing m={m}: M-row q8 {us_q:.1} us/mix vs widen+bf16 chain {us_c:.1} us/mix ({:.2}x)", us_c / us_q);
    println!("*** PASS (qwen4moe hc_mix_decode_q8 M-row: rows == m=1, within bf16 chain bounds) ***");
}
