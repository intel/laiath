// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp PLE mix kernel (`laiath_ple_mix_f32`, sycl/ple_mix.cpp) vs an f64 CPU oracle
//! (task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K7, contract C-PLE; design doc
//! LAIATH PR #1795, K7-ple.md).
//!
//! Gates: per token, the hidden delta (out - in) vs the oracle delta: rel-L2 <= 1e-4 and
//! cosine >= 0.9999; gate |err| <= 1e-5; conv state and conv input x rel-L2 <= 1e-5. Decode
//! (T=1 steps), one-shot prefill and chunked prefill are bit-exact to each other; 8 runs are
//! bit-exact (R2R); invalid args return -4. Both gate signs are exercised (positive control).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_ple_mix_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::ple::laiath_ple_mix_f32;

const EPS: f32 = 1e-6;
const R2R_RUNS: usize = 8;

/// (streams S, dim D, conv kernel K, dilation)
#[derive(Clone, Copy, Debug)]
struct Shape { s: usize, d: usize, k: usize, dil: usize }
impl Shape {
    fn c(&self) -> usize { self.s * self.d }
    fn h(&self) -> usize { (self.k - 1) * self.dil }
}
/// qwen4exp: 4 hc streams x 2560, ple_conv_kernel 4 dilated by ngram_size 3 -> state [10240, 9].
const PROD: Shape = Shape { s: 4, d: 2560, k: 4, dil: 3 };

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
    fn f32s(&mut self, n: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n).map(|_| bias + scale * self.unit()).collect()
    }
}

/// Host copy of every input of one call.
#[derive(Clone)]
struct Inputs {
    key: Vec<f32>, value: Vec<f32>, hidden: Vec<f32>,
    nk: Vec<f32>, nq: Vec<f32>, nc: Vec<f32>,
    w16: Vec<u16>, state: Vec<f32>,
}

fn make_inputs(rng: &mut Rng, sh: Shape, t: usize, zero_state: bool) -> Inputs {
    let c = sh.c();
    let w16 = (0..c * sh.k).map(|_| half::f16::from_f32(0.6 * rng.unit()).to_bits()).collect();
    Inputs {
        key: rng.f32s(t * c, 1.0, 0.0),
        value: rng.f32s(t * sh.d, 1.0, 0.0),
        hidden: rng.f32s(t * c, 2.0, 0.0),
        nk: rng.f32s(c, 0.5, 1.0),
        nq: rng.f32s(c, 0.5, 1.0),
        nc: rng.f32s(c, 0.5, 1.0),
        w16,
        state: if zero_state { vec![0.0; c * sh.h()] } else { rng.f32s(c * sh.h(), 1.0, 0.0) },
    }
}

struct OracleOut { delta: Vec<f64>, gate: Vec<f64>, x: Vec<f64>, state: Vec<f64> }

/// f64 reference of C-PLE (plan.md s6.2) over T tokens starting from `inp.state`.
fn oracle(sh: Shape, t_n: usize, inp: &Inputs) -> OracleOut {
    let (s_n, d, c, k_n, h) = (sh.s, sh.d, sh.c(), sh.k, sh.h());
    let df = d as f64;
    let eps = EPS as f64;
    let w: Vec<f64> = inp.w16.iter().map(|&b| half::f16::from_bits(b).to_f64()).collect();
    let mut gate = vec![0f64; t_n * s_n];
    let mut x = vec![0f64; t_n * c];
    let mut gv = vec![0f64; t_n * c];
    for t in 0..t_n {
        let v = &inp.value[t * d..(t + 1) * d];
        for s in 0..s_n {
            let r = t * c + s * d;
            let key = &inp.key[r..r + d];
            let hid = &inp.hidden[r..r + d];
            let ms = |a: &[f32]| a.iter().map(|&e| (e as f64) * (e as f64)).sum::<f64>() / df;
            let rk = 1.0 / (ms(key) + eps).sqrt();
            let rq = 1.0 / (ms(hid) + eps).sqrt();
            let mut dot = 0f64;
            for i in 0..d {
                let kn = key[i] as f64 * rk * inp.nk[s * d + i] as f64;
                let qn = hid[i] as f64 * rq * inp.nq[s * d + i] as f64;
                dot += kn * qn;
            }
            let sc = dot / df.sqrt();
            let g = 1.0 / (1.0 + (-(sc.signum() * sc.abs().sqrt())).exp());
            let g = if sc == 0.0 { 0.5 } else { g };
            gate[t * s_n + s] = g;
            let mut ss = 0f64;
            for i in 0..d {
                let e = g * v[i] as f64;
                gv[r + i] = e;
                ss += e * e;
            }
            let rc = 1.0 / (ss / df + eps).sqrt();
            for i in 0..d {
                x[r + i] = gv[r + i] * rc * inp.nc[s * d + i] as f64;
            }
        }
    }
    // [state | x] per channel, conv dilated, causal.
    let z = |cc: usize, col: i64| -> f64 {
        if col < h as i64 { inp.state[cc * h + col as usize] as f64 } else { x[(col as usize - h) * c + cc] }
    };
    let mut delta = vec![0f64; t_n * c];
    for t in 0..t_n {
        for cc in 0..c {
            let mut y = 0f64;
            for k in 0..k_n {
                let col = (t + h) as i64 - ((k_n - 1 - k) * sh.dil) as i64;
                y += w[cc * k_n + k] * z(cc, col);
            }
            delta[t * c + cc] = gv[t * c + cc] + y / (1.0 + (-y).exp());
        }
    }
    let mut state = vec![0f64; c * h];
    for cc in 0..c {
        for j in 0..h {
            state[cc * h + j] = z(cc, (t_n + j) as i64);
        }
    }
    OracleOut { delta, gate, x, state }
}

struct Dev {
    key: DeviceBuffer<f32>, value: DeviceBuffer<f32>, hidden: DeviceBuffer<f32>,
    nk: DeviceBuffer<f32>, nq: DeviceBuffer<f32>, nc: DeviceBuffer<f32>,
    w16: DeviceBuffer<u16>, state: DeviceBuffer<f32>, gate: DeviceBuffer<f32>,
}

impl Dev {
    fn new(gpu: &GpuDevice, sh: Shape, t_max: usize) -> Dev {
        let c = sh.c();
        Dev {
            key: gpu.alloc(t_max * c).unwrap(), value: gpu.alloc(t_max * sh.d).unwrap(),
            hidden: gpu.alloc(t_max * c).unwrap(), nk: gpu.alloc(c).unwrap(),
            nq: gpu.alloc(c).unwrap(), nc: gpu.alloc(c).unwrap(),
            w16: gpu.alloc(c * sh.k).unwrap(), state: gpu.alloc(c * sh.h()).unwrap(),
            gate: gpu.alloc(t_max * sh.s).unwrap(),
        }
    }
    fn upload_weights_state(&self, inp: &Inputs) {
        self.nk.copy_from_host(&inp.nk).unwrap();
        self.nq.copy_from_host(&inp.nq).unwrap();
        self.nc.copy_from_host(&inp.nc).unwrap();
        self.w16.copy_from_host(&inp.w16).unwrap();
        self.state.copy_from_host(&inp.state).unwrap();
    }
    /// Uploads tokens [t0, t0+n) of `inp` and runs one call over them (state is left on device).
    fn run(&self, gpu: &GpuDevice, sh: Shape, inp: &Inputs, t0: usize, n: usize) {
        let (c, d) = (sh.c(), sh.d);
        self.key.copy_from_host_offset(&inp.key[t0 * c..(t0 + n) * c]);
        self.value.copy_from_host_offset(&inp.value[t0 * d..(t0 + n) * d]);
        self.hidden.copy_from_host_offset(&inp.hidden[t0 * c..(t0 + n) * c]);
        let rc = unsafe {
            laiath_ple_mix_f32(
                self.key.as_mut_ptr(), self.value.as_ptr(), self.hidden.as_mut_ptr(),
                self.nk.as_ptr(), self.nq.as_ptr(), self.nc.as_ptr(), self.w16.as_ptr(),
                self.state.as_mut_ptr(), self.gate.as_mut_ptr(),
                n as i32, sh.s as i32, d as i32, sh.k as i32, sh.dil as i32, EPS,
            )
        };
        assert_eq!(rc, 0, "laiath_ple_mix_f32 rc");
        gpu.sync();
    }
}

trait PrefixUpload<T> { fn copy_from_host_offset(&self, data: &[T]); }
impl<T: Copy> PrefixUpload<T> for DeviceBuffer<T> {
    /// Upload into the buffer prefix (buffers are sized for the largest call; copy_from_host
    /// accepts a shorter slice).
    fn copy_from_host_offset(&self, data: &[T]) { self.copy_from_host(data).unwrap(); }
}

fn read<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    b.copy_to_host(&mut v).unwrap();
    v
}

fn rel_l2(g: &[f32], r: &[f64]) -> f64 {
    let (mut e2, mut r2) = (0f64, 0f64);
    for (a, b) in g.iter().zip(r) {
        e2 += (*a as f64 - b) * (*a as f64 - b);
        r2 += b * b;
    }
    (e2 / r2.max(1e-30)).sqrt()
}

fn cosine(g: &[f64], r: &[f64]) -> f64 {
    let (mut gg, mut rr, mut gr) = (0f64, 0f64, 0f64);
    for (a, b) in g.iter().zip(r) { gg += a * a; rr += b * b; gr += a * b; }
    gr / (gg.sqrt() * rr.sqrt()).max(1e-30)
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ple_mix_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(7);
    let shapes = [
        (PROD, vec![1usize, 2, 5, 9, 10, 64, 300]),
        (Shape { s: 3, d: 700, k: 3, dil: 2 }, vec![1, 4, 17]),
        (Shape { s: 4, d: 2560, k: 4, dil: 1 }, vec![1, 6]),
    ];
    let (mut gate_lo, mut gate_hi) = (false, false);
    for (sh, ts) in &shapes {
        let t_max = *ts.iter().max().unwrap();
        let dev = Dev::new(&gpu, *sh, t_max);
        for &t in ts {
            for zero_state in [false, true] {
                let inp = make_inputs(&mut rng, *sh, t, zero_state);
                let o = oracle(*sh, t, &inp);
                dev.upload_weights_state(&inp);
                dev.run(&gpu, *sh, &inp, 0, t);
                let c = sh.c();
                let hid = read(&dev.hidden, t * c);
                let gate = read(&dev.gate, t * sh.s);
                let x = read(&dev.key, t * c);
                let st = read(&dev.state, c * sh.h());
                assert!(hid.iter().chain(&st).all(|v| v.is_finite()), "{sh:?} T={t}: non-finite output");
                let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
                for tt in 0..t {
                    let r = tt * c..(tt + 1) * c;
                    let gd: Vec<f64> = hid[r.clone()].iter().zip(&inp.hidden[r.clone()])
                        .map(|(&a, &b)| a as f64 - b as f64).collect();
                    let od = &o.delta[r];
                    let (mut e2, mut r2) = (0f64, 0f64);
                    for (a, b) in gd.iter().zip(od) { e2 += (a - b) * (a - b); r2 += b * b; }
                    let rel = (e2 / r2.max(1e-30)).sqrt();
                    let cos = cosine(&gd, od);
                    worst_rel = worst_rel.max(rel);
                    worst_cos = worst_cos.min(cos);
                    assert!(rel <= 1e-4, "{sh:?} T={t} token {tt}: delta rel-L2 {rel:.3e} > 1e-4");
                    assert!(cos >= 0.9999, "{sh:?} T={t} token {tt}: delta cosine {cos:.8} < 0.9999");
                }
                let gerr = gate.iter().zip(&o.gate).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
                assert!(gerr <= 1e-5, "{sh:?} T={t}: gate max err {gerr:.3e}");
                gate_lo |= o.gate.iter().any(|&g| g < 0.45);
                gate_hi |= o.gate.iter().any(|&g| g > 0.55);
                let xr = rel_l2(&x, &o.x);
                let sr = rel_l2(&st, &o.state);
                assert!(xr <= 1e-5, "{sh:?} T={t}: x rel-L2 {xr:.3e}");
                assert!(sr <= 1e-5, "{sh:?} T={t}: state rel-L2 {sr:.3e}");
                println!("  {sh:?} T={t:3} zero_state={zero_state}: delta worst rel-L2 {worst_rel:.3e} cos {worst_cos:.9} gate err {gerr:.2e} x {xr:.2e} state {sr:.2e}");
            }
        }
    }
    assert!(gate_lo && gate_hi, "positive control: both gate signs must be exercised");
    println!("*** PASS ple_mix vs cpu oracle ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ple_mix_decode_prefill_chunk_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let sh = PROD;
    let c = sh.c();
    let t_n = 23usize;
    let mut rng = Rng::new(11);
    let inp = make_inputs(&mut rng, sh, t_n, false);
    let dev = Dev::new(&gpu, sh, t_n);
    let mut results: Vec<(String, Vec<u32>, Vec<u32>)> = Vec::new();
    for (name, chunks) in [
        ("prefill", vec![t_n]),
        ("decode", vec![1usize; t_n]),
        ("chunks 7+1+15", vec![7, 1, 15]),
        ("chunks 2+9+12", vec![2, 9, 12]),
    ] {
        dev.upload_weights_state(&inp);
        let mut hid = Vec::with_capacity(t_n * c);
        let mut t0 = 0;
        for n in chunks {
            dev.run(&gpu, sh, &inp, t0, n);
            hid.extend(read(&dev.hidden, n * c));
            t0 += n;
        }
        let st = read(&dev.state, c * sh.h());
        results.push((name.to_string(), bits(&hid), bits(&st)));
    }
    for r in &results[1..] {
        assert!(r.1 == results[0].1, "{} hidden differs from one-shot prefill", r.0);
        assert!(r.2 == results[0].2, "{} conv state differs from one-shot prefill", r.0);
        println!("  {}: hidden + state bit-exact vs one-shot prefill", r.0);
    }
    // Positive control: the conv state is actually read (a different start state changes t < H).
    let mut other = inp.clone();
    other.state.iter_mut().for_each(|v| *v = -*v);
    dev.upload_weights_state(&other);
    dev.run(&gpu, sh, &other, 0, t_n);
    let hid2 = bits(&read(&dev.hidden, t_n * c));
    assert!(hid2[..c] != results[0].1[..c], "positive control: start state did not change token 0");
    assert!(hid2[sh.h() * c..] == results[0].1[sh.h() * c..], "tokens >= H must not depend on the start state");
    println!("*** PASS ple_mix decode/prefill/chunk bit-exact ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ple_mix_r2r_and_arg_guard() {
    let gpu = GpuDevice::init().expect("GPU init");
    let sh = PROD;
    let c = sh.c();
    let mut rng = Rng::new(13);
    for t_n in [1usize, 64] {
        let inp = make_inputs(&mut rng, sh, t_n, false);
        let dev = Dev::new(&gpu, sh, t_n);
        dev.upload_weights_state(&inp);
        // gate scratch is intentionally never zeroed between runs (r2r_util residue rule);
        // the in-place inputs (key, hidden, state) are re-uploaded because the call consumes them.
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            dev.state.copy_from_host(&inp.state).unwrap();
            dev.run(&gpu, sh, &inp, 0, t_n);
            let mut out = Vec::new();
            for v in [read(&dev.hidden, t_n * c), read(&dev.key, t_n * c), read(&dev.state, c * sh.h()), read(&dev.gate, t_n * sh.s)] {
                out.extend(v.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            }
            out
        });
        println!("  T={t_n}: {R2R_RUNS} runs bit-exact");
    }
    let d = gpu.alloc::<f32>(64).unwrap();
    let w = gpu.alloc::<u16>(64).unwrap();
    let p = d.as_mut_ptr();
    let call = |t: i32, k: i32, dil: i32, null_state: bool| unsafe {
        laiath_ple_mix_f32(p, p, p, p, p, p, w.as_ptr(),
                           if null_state { std::ptr::null_mut() } else { p }, p, t, 4, 2, k, dil, EPS)
    };
    assert_eq!(call(0, 4, 3, false), -4, "n_tokens 0");
    assert_eq!(call(1, 1, 3, false), -4, "conv_k 1");
    assert_eq!(call(1, 4, 0, false), -4, "dilation 0");
    assert_eq!(call(1, 4, 3, true), -4, "null state");
    println!("*** PASS ple_mix r2r + arg guard ***");
}
