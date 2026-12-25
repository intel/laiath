// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP block all-Q5_K MoE (sycl/qwen4moe_mtp_moe.cpp): bit-identity against the 13-launch route of
//! `qwen4moe_mtp.rs` `mtp_moe_q5k` (batched + q5k-mrow arms), m = 1..=8, random Q5_K weights of the block-40 shape
//! (hidden 2048, ffn 512, 256 experts, top 8), two router rows made equal (exact logit tie), plus a timing of both.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_mtp_moe_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch;
use laiath_kernels::elementwise_q4_0 as el;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View, MTP_MOE_M_MAX};
use laiath_kernels::qwen4moe_mtp_rows::{
    laiath_qwen4moe_q5k_mrow, laiath_qwen4moe_router_gate_rows, laiath_qwen4moe_rows_bcast_f32, Q5kMrowMat,
};
use std::time::Instant;

const H: usize = 2048;
const F: usize = 512;
const E: usize = 256;
const K: usize = 8;
// The 13-launch reference route is compared at m <= 8 (KB2 raised MTP_MOE_M_MAX to 80; the R-row path is
// checked against m = 1 calls by gpu_qwen4moe_batch_moe_test.rs).
const MM: usize = 8;
const _: () = assert!(MTP_MOE_M_MAX >= MM);

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

fn read<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

struct W5 {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
}

impl W5 {
    fn view(&self) -> Q5View {
        Q5View {
            d: self.d.as_ptr() as *const u8, dmin: self.dmin.as_ptr() as *const u8, sc: self.sc.as_ptr(),
            qh: self.qh.as_ptr(), qs: self.qs.as_ptr(),
        }
    }
    fn mat(&self, out: *mut f32, nrows: usize) -> Q5kMrowMat {
        let v = self.view();
        Q5kMrowMat { d: v.d, dmin: v.dmin, sc: v.sc, qh: v.qh, qs: v.qs, out, nrows: nrows as i32 }
    }
}

fn make_w5(gpu: &GpuDevice, rows: usize, cols: usize, r: &mut Rng) -> W5 {
    let nb = rows * cols / 256;
    let mut f16 = |lo: f32, span: f32| half::f16::from_f32(10f32.powf(lo + span * r.unit())).to_bits();
    let d: Vec<u16> = (0..nb).map(|i| if i == 3 { 0 } else { f16(-3.0, 1.0) }).collect();
    let dmin: Vec<u16> = (0..nb).map(|_| f16(-3.5, 1.0)).collect();
    W5 {
        d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &r.bytes(nb * 12)), qh: up(gpu, &r.bytes(nb * 32)),
        qs: up(gpu, &r.bytes(nb * 128)),
    }
}

struct Scr {
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    xrep: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down: DeviceBuffer<f32>,
    sh_gate: DeviceBuffer<f32>,
    sh_up: DeviceBuffer<f32>,
    sh_act: DeviceBuffer<f32>,
    sh_down: DeviceBuffer<f32>,
    sh_scalar: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
    out: DeviceBuffer<f32>,
}

fn scr(gpu: &GpuDevice) -> Scr {
    let a = |n: usize| gpu.alloc::<f32>(n).unwrap();
    Scr {
        logits: a(MM * E), idx: gpu.alloc::<i32>(MM * K).unwrap(), wgt: a(MM * K), xrep: a(MM * K * H),
        gate: a(MM * K * F), up: a(MM * K * F), act: a(MM * K * F), down: a(MM * K * H), sh_gate: a(MM * F),
        sh_up: a(MM * F), sh_act: a(MM * F), sh_down: a(MM * H), sh_scalar: a(MM), ctr: up(gpu, &[0u32; 16]),
        out: a(MM * H),
    }
}

struct Model {
    router: DeviceBuffer<f32>,
    sgate_w: DeviceBuffer<f32>,
    rg: W5,
    ru: W5,
    rd: W5,
    sg: W5,
    su: W5,
    sd: W5,
}

/// The 13-launch route (qwen4moe_mtp.rs mtp_moe_q5k, batched + q5k-mrow arms).
fn old_route(md: &Model, x: *const f32, s: &Scr, m: usize) {
    let (mi, rows) = (m as i32, m * K);
    unsafe {
        assert_eq!(laiath_qwen4moe_router_gate_rows(md.router.as_ptr(), s.logits.as_mut_ptr(), E as i32,
            md.sgate_w.as_ptr(), s.sh_scalar.as_mut_ptr(), 1, x, mi, H as i32), 0);
        assert_eq!(el::laiath_top_k_softmax_batched(s.logits.as_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), mi,
            E as i32, K as i32), 0);
        assert_eq!(laiath_qwen4moe_rows_bcast_f32(s.xrep.as_mut_ptr(), x, rows as i32, K as i32, H as i32), 0);
        let mv = |w: &W5, input: *const f32, dst: *mut f32, nrows: usize, ncols: usize| {
            let v = w.view();
            laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(v.d, v.dmin, v.sc, v.qh, v.qs, s.idx.as_ptr(), input,
                dst, nrows as i32, ncols as i32, rows as i32)
        };
        assert_eq!(mv(&md.rg, s.xrep.as_ptr(), s.gate.as_mut_ptr(), F, H), 0);
        assert_eq!(mv(&md.ru, s.xrep.as_ptr(), s.up.as_mut_ptr(), F, H), 0);
        assert_eq!(el::laiath_esimd_swiglu(s.gate.as_ptr(), s.up.as_ptr(), s.act.as_mut_ptr(), (rows * F) as i32), 0);
        assert_eq!(mv(&md.rd, s.act.as_ptr(), s.down.as_mut_ptr(), H, F), 0);
        assert_eq!(el::laiath_moe_weighted_sum_f32_m(s.down.as_ptr(), s.wgt.as_ptr(), std::ptr::null(), s.out.as_mut_ptr(),
            std::ptr::null_mut(), mi, K as i32, H as i32), 0);
        assert_eq!(laiath_qwen4moe_q5k_mrow([md.sg.mat(s.sh_gate.as_mut_ptr(), F), md.su.mat(s.sh_up.as_mut_ptr(), F),
            Q5kMrowMat::NONE], x, H as i32, mi), 0);
        assert_eq!(el::laiath_esimd_swiglu(s.sh_gate.as_ptr(), s.sh_up.as_ptr(), s.sh_act.as_mut_ptr(), (m * F) as i32), 0);
        assert_eq!(laiath_qwen4moe_q5k_mrow([md.sd.mat(s.sh_down.as_mut_ptr(), H), Q5kMrowMat::NONE, Q5kMrowMat::NONE],
            s.sh_act.as_ptr(), F as i32, mi), 0);
        assert_eq!(el::laiath_esimd_sigmoid(s.sh_scalar.as_ptr(), s.sh_scalar.as_mut_ptr(), mi), 0);
        assert_eq!(el::laiath_scaled_add_ptr_m(s.out.as_mut_ptr(), s.sh_down.as_ptr(), s.sh_scalar.as_ptr(), mi, H as i32), 0);
    }
}

fn new_route(md: &Model, x: *const f32, s: &Scr, m: usize) -> i32 {
    let scr = MtpMoeScratch {
        logits: s.logits.as_mut_ptr(), idx: s.idx.as_mut_ptr(), wgt: s.wgt.as_mut_ptr(), sh_gate: s.sh_gate.as_mut_ptr(),
        sh_up: s.sh_up.as_mut_ptr(), sh_act: s.sh_act.as_mut_ptr(), sh_scalar: s.sh_scalar.as_mut_ptr(),
        act: s.act.as_mut_ptr(), ctr: s.ctr.as_mut_ptr(),
    };
    unsafe {
        laiath_qwen4moe_mtp_moe_q5k([md.rg.view(), md.ru.view(), md.rd.view()], [md.sg.view(), md.su.view(), md.sd.view()],
            md.router.as_ptr(), md.sgate_w.as_ptr(), x, s.out.as_mut_ptr(), m as i32, scr, H as i32, F as i32, E as i32,
            K as i32)
    }
}

fn model(gpu: &GpuDevice) -> Model {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut router: Vec<f32> = (0..E * H).map(|_| (r.unit() - 0.5) * 0.05).collect();
    // Exact logit tie: experts 9 and 200 share a router row.
    let row5: Vec<f32> = router[5 * H..6 * H].to_vec();
    router[9 * H..10 * H].copy_from_slice(&row5);
    router[200 * H..201 * H].copy_from_slice(&row5);
    let sgate: Vec<f32> = (0..H).map(|_| (r.unit() - 0.5) * 0.05).collect();
    Model {
        router: up(gpu, &router), sgate_w: up(gpu, &sgate), rg: make_w5(gpu, E * F, H, &mut r),
        ru: make_w5(gpu, E * F, H, &mut r), rd: make_w5(gpu, E * H, F, &mut r), sg: make_w5(gpu, F, H, &mut r),
        su: make_w5(gpu, F, H, &mut r), sd: make_w5(gpu, H, F, &mut r),
    }
}

fn make_x(gpu: &GpuDevice) -> DeviceBuffer<f32> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    let x: Vec<f32> = (0..MM * H).map(|i| (r.unit() - 0.5) * (1.0 + (i / H) as f32 * 0.5)).collect();
    up(gpu, &x)
}



fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Nightly", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none", judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_mtp_moe_q5k_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let md = model(&gpu);
    let x = make_x(&gpu);
    // Tie row: token 7 is the router row 5 itself scaled, so experts 5, 9, 200 score highest and tie.
    {
        let mut hx = read(&x, MM * H);
        let rrow = read(&md.router, E * H);
        for c in 0..H {
            hx[7 * H + c] = rrow[5 * H + c] * 40.0;
        }
        x.copy_from_host(&hx).unwrap();
    }
    let (a, b) = (scr(&gpu), scr(&gpu));
    let mut fails = Vec::new();
    for round in 0..2 {
        for m in 1..=MM {
            old_route(&md, x.as_ptr(), &a, m);
            assert_eq!(new_route(&md, x.as_ptr(), &b, m), 0);
            gpu.sync();
            let (oa, ob) = (read(&a.out, m * H), read(&b.out, m * H));
            let (ia, ib) = (read(&a.idx, m * K), read(&b.idx, m * K));
            let (wa, wb) = (read(&a.wgt, m * K), read(&b.wgt, m * K));
            let diff = bits(&oa).iter().zip(bits(&ob)).filter(|(p, q)| **p != *q).count();
            let max = oa.iter().zip(&ob).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            let nd = |x: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>, n: usize| {
                bits(&read(x, n)).iter().zip(bits(&read(y, n))).filter(|(p, q)| **p != *q).count()
            };
            println!("MTP_MOE parts m={m} sh_gate={} sh_up={} sh_act={} sh_scalar(raw/sig)={} act={}",
                nd(&a.sh_gate, &b.sh_gate, m * F), nd(&a.sh_up, &b.sh_up, m * F), nd(&a.sh_act, &b.sh_act, m * F),
                nd(&a.sh_scalar, &b.sh_scalar, m), nd(&a.act, &b.act, m * K * F));
            let ok = diff == 0 && ia == ib && bits(&wa) == bits(&wb) && oa.iter().all(|v| v.is_finite());
            println!("MTP_MOE round={round} m={m} out_bit_diffs={diff} max_abs={max:e} idx_eq={} wgt_eq={} ok={ok}",
                ia == ib, bits(&wa) == bits(&wb));
            if m == MM && round == 0 {
                println!("MTP_MOE tie row idx old={:?} new={:?}", &ia[7 * K..8 * K], &ib[7 * K..8 * K]);
            }
            if !ok {
                fails.push((round, m));
            }
            let ctr = read(&b.ctr, 1);
            assert_eq!(ctr[0], 0, "ticket not reset");
        }
    }
    assert!(fails.is_empty(), "fused MoE differs from the 13-launch route: {fails:?}");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Nightly", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none", judgment = "structural"
)]
#[test]
#[ignore]
fn qwen4moe_mtp_moe_q5k_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let md = model(&gpu);
    let x = make_x(&gpu);
    let (a, b) = (scr(&gpu), scr(&gpu));
    for m in [1usize, 2, 3, 5, 8] {
        let iters = 200;
        let mut t = [0f64; 2];
        for rep in 0..3 {
            for (arm, tt) in t.iter_mut().enumerate() {
                for _ in 0..10 {
                    if arm == 0 { old_route(&md, x.as_ptr(), &a, m) } else { assert_eq!(new_route(&md, x.as_ptr(), &b, m), 0) }
                }
                gpu.sync();
                let t0 = Instant::now();
                for _ in 0..iters {
                    if arm == 0 { old_route(&md, x.as_ptr(), &a, m) } else { assert_eq!(new_route(&md, x.as_ptr(), &b, m), 0) }
                }
                gpu.sync();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                if rep == 0 || us < *tt { *tt = us; }
            }
        }
        println!("MTP_MOE_TIME m={m} old13_us={:.1} new3_us={:.1} saving_us={:.1}", t[0], t[1], t[0] - t[1]);
    }
}
