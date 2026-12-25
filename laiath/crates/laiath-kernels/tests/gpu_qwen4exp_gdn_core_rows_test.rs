// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp GDN decode core in ONE launch (`laiath_qwen4exp_gdn_core_rows`, sycl/esimd_qwen4exp_gdn_core_rows.cpp,
//! task 12-11-qwen38-flash-iq2-mtp perf fusion F1) against the per-launch F32 decode chain it replaces, run once
//! per row exactly as layers/gdn.rs launches it (the pre-change launch shapes, `laiath_esimd_sigmoid` in its
//! legacy shape):
//!   bf16w_matvec_f32io_m(ssm_alpha, m=1), (ssm_beta, m=1) -> conv1d_decode_silu -> qkv_split_expand -> gdn_gate
//!   -> esimd_sigmoid(beta, 48) -> esimd_gated_delta_net(n_tokens 1) -> esimd_rms_norm(48 x 128) -> sigmoid(gate)
//!   -> esimd_mul, conv state ping-pong, the state checkpoint copied after each row.
//! Every row of every window must be BIT-EQUAL: out rows, the live state, the conv tail and the m-1 checkpoint
//! slots, for m = 1..5 in rotation over 3 x 5 windows on a state both sides carry forward. Synthetic data at the
//! trunk shapes with wide ranges (softplus x > 20 branch, |gate| up to 12, |qkv| up to 4). Controls: rows differ,
//! the state moves. Then the launch-shape proof of `laiath_esimd_sigmoid` (wide tail == legacy, bitwise) and the
//! -4 argument contract.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_qwen4exp_gdn_core_rows_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
use laiath_kernels::elementwise::{
    laiath_conv1d_decode_silu, laiath_esimd_mul, laiath_esimd_rms_norm, laiath_esimd_sigmoid, laiath_gdn_gate,
    laiath_qkv_split_expand, laiath_sigmoid,
};
use laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_gdn::{
    laiath_esimd_sigmoid_mode, laiath_qwen4exp_gdn_core_rows, GDN_CORE_ROWS_MAX_M, GDN_CORE_ROWS_SHAPE,
};

const NQK: usize = 16;
const NV: usize = 48;
const SK: usize = 128;
const HID: usize = 2560;
const QKV: usize = 2 * NQK * SK + NV * SK;
const VD: usize = NV * SK;
const ST: usize = NV * SK * SK;
const CS: usize = QKV * 3;
const EPS: f32 = 1e-6;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unit(s: &mut u64) -> f32 {
    ((lcg(s) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
}
fn f32s(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n).map(|_| unit(&mut s) * scale).collect()
}
fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
fn zeros(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
    up(gpu, &vec![0f32; n])
}
fn down(gpu: &GpuDevice, p: *const f32, n: usize) -> Vec<u32> {
    gpu.sync();
    let mut v = vec![0f32; n];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, p as *const u8, (n * 4) as i64)
    };
    assert_eq!(rc, 0, "d2h");
    v.iter().map(|x| x.to_bits()).collect()
}
fn ndiff(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}
fn d2d(dst: *mut f32, src: *const f32, n: usize) {
    let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst as *mut u8, src as *const u8, (n * 4) as i64) };
    assert_eq!(rc, 0, "d2d");
}

/// Layer constants of one synthetic GDN layer.
struct Layer {
    w_alpha: DeviceBuffer<u16>,
    w_beta: DeviceBuffer<u16>,
    conv_w: DeviceBuffer<f32>,
    ssm_a: DeviceBuffer<f32>,
    dt_bias: DeviceBuffer<f32>,
    ssm_norm: DeviceBuffer<f32>,
}

fn layer(gpu: &GpuDevice, seed: u64) -> Layer {
    let wa: Vec<u16> = f32s(NV * HID, 0.05, seed ^ 1).iter().map(|&v| bf16_bits(v)).collect();
    let wb: Vec<u16> = f32s(NV * HID, 0.05, seed ^ 2).iter().map(|&v| bf16_bits(v)).collect();
    let mut s = seed ^ 3;
    // ssm_a = -exp(A_log) in [-8, -0.01]; dt_bias in [-25, 25] so a few heads take the softplus x > 20 branch.
    let ssm_a: Vec<f32> = (0..NV).map(|_| -(0.01 + 4.0 * (unit(&mut s) + 1.0))).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|_| 25.0 * unit(&mut s)).collect();
    let ssm_norm: Vec<f32> = (0..SK).map(|_| 1.0 + 0.3 * unit(&mut s)).collect();
    Layer {
        w_alpha: up(gpu, &wa),
        w_beta: up(gpu, &wb),
        conv_w: up(gpu, &f32s(QKV * 4, 0.6, seed ^ 4)),
        ssm_a: up(gpu, &ssm_a),
        dt_bias: up(gpu, &dt_bias),
        ssm_norm: up(gpu, &ssm_norm),
    }
}

/// Chain scratch (one row) + its ping-pong conv state and its state.
struct Chain {
    alpha: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    conv_out: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v_out: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    cs: [DeviceBuffer<f32>; 2],
    cur: usize,
    state: DeviceBuffer<f32>,
}

/// One decode row through the chain launches; out row -> `out`.
fn chain_row(l: &Layer, c: &mut Chain, x: *const f32, qkv: *const f32, gate_in: *const f32, out: *mut f32) {
    let scale = 1.0 / (SK as f32).sqrt();
    let (cs_in, cs_out) = (c.cs[c.cur].as_ptr(), c.cs[1 - c.cur].as_mut_ptr());
    unsafe {
        assert_eq!(laiath_bf16w_matvec_f32io_m(l.w_alpha.as_ptr(), x, c.alpha.as_mut_ptr(), 1, NV as i32, HID as i32), 0);
        assert_eq!(laiath_bf16w_matvec_f32io_m(l.w_beta.as_ptr(), x, c.beta.as_mut_ptr(), 1, NV as i32, HID as i32), 0);
        d2d(c.gate.as_mut_ptr(), gate_in, VD);
        assert_eq!(laiath_conv1d_decode_silu(cs_in, qkv, l.conv_w.as_ptr(), c.conv_out.as_mut_ptr(), cs_out, QKV as i32), 0);
        assert_eq!(
            laiath_qkv_split_expand(c.conv_out.as_ptr(), c.q.as_mut_ptr(), c.k.as_mut_ptr(), c.v_out.as_mut_ptr(),
                NQK as i32, NV as i32, SK as i32), 0);
        assert_eq!(laiath_gdn_gate(c.alpha.as_ptr(), l.ssm_a.as_ptr(), l.dt_bias.as_ptr(), c.alpha.as_mut_ptr(), NV as i32, NV as i32), 0);
        // the pre-change launch shape of laiath_esimd_sigmoid (n = 48: one work-item walks the tail)
        assert_eq!(laiath_esimd_sigmoid_mode(c.beta.as_ptr(), c.beta.as_mut_ptr(), NV as i32, 0), 0);
        assert_eq!(
            laiath_esimd_gated_delta_net(c.q.as_ptr(), c.k.as_ptr(), c.v_out.as_ptr(), c.alpha.as_ptr(), c.beta.as_ptr(),
                c.state.as_mut_ptr(), c.norm.as_mut_ptr(), 1, NV as i32, NQK as i32, SK as i32, SK as i32, scale), 0);
        assert_eq!(laiath_esimd_rms_norm(c.norm.as_ptr(), l.ssm_norm.as_ptr(), c.v_out.as_mut_ptr(), NV as i32, SK as i32, EPS), 0);
        assert_eq!(laiath_sigmoid(c.gate.as_ptr(), c.gate.as_mut_ptr(), VD as i32), 0);
        assert_eq!(laiath_esimd_mul(c.v_out.as_ptr(), c.gate.as_ptr(), c.v_out.as_mut_ptr(), VD as i32), 0);
    }
    d2d(out, c.v_out.as_ptr(), VD);
    c.cur = 1 - c.cur;
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q4e_gdn_core_rows_equals_chain() {
    assert_eq!(GDN_CORE_ROWS_SHAPE, (NQK, NV, SK, HID));
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0 / (SK as f32).sqrt();
    let mm = GDN_CORE_ROWS_MAX_M;
    let mut total = 0usize;
    for (li, seed) in [0x51u64, 0xA7].iter().enumerate() {
        let l = layer(&gpu, *seed);
        let st0 = f32s(ST, 0.05, seed ^ 9);
        let cs0 = f32s(CS, 1.5, seed ^ 10);
        let mut c = Chain {
            alpha: zeros(&gpu, NV), beta: zeros(&gpu, NV), conv_out: zeros(&gpu, QKV), q: zeros(&gpu, VD),
            k: zeros(&gpu, VD), v_out: zeros(&gpu, VD), norm: zeros(&gpu, VD), gate: zeros(&gpu, VD),
            cs: [up(&gpu, &cs0), zeros(&gpu, CS)], cur: 0, state: up(&gpu, &st0),
        };
        // fused side: its own state and ping-pong conv pair, slots
        let f_state = up(&gpu, &st0);
        let f_cs = [up(&gpu, &cs0), zeros(&gpu, CS)];
        let mut f_cur = 0usize;
        let f_slot_st: Vec<DeviceBuffer<f32>> = (0..mm - 1).map(|_| zeros(&gpu, ST)).collect();
        let f_slot_cs: Vec<DeviceBuffer<f32>> = (0..mm - 1).map(|_| zeros(&gpu, CS)).collect();
        let c_slot_st: Vec<DeviceBuffer<f32>> = (0..mm - 1).map(|_| zeros(&gpu, ST)).collect();
        let c_slot_cs: Vec<DeviceBuffer<f32>> = (0..mm - 1).map(|_| zeros(&gpu, CS)).collect();
        let (f_out, c_out) = (zeros(&gpu, mm * VD), zeros(&gpu, mm * VD));
        for w in 0..15usize {
            let m = 1 + (w + li) % mm;
            let ws = seed.wrapping_mul(1000) + w as u64;
            let x = up(&gpu, &f32s(m * HID, 2.0, ws ^ 0x11));
            let qkv = up(&gpu, &f32s(m * QKV, 4.0, ws ^ 0x12));
            let gate = up(&gpu, &f32s(m * VD, 12.0, ws ^ 0x13));
            let st_before = down(&gpu, c.state.as_ptr(), ST);
            // chain: m rows, checkpoint copies after rows 0..m-2
            for r in 0..m {
                chain_row(&l, &mut c, unsafe { x.as_ptr().add(r * HID) }, unsafe { qkv.as_ptr().add(r * QKV) },
                    unsafe { gate.as_ptr().add(r * VD) }, unsafe { c_out.as_mut_ptr().add(r * VD) });
                if r + 1 < m {
                    d2d(c_slot_st[r].as_mut_ptr(), c.state.as_ptr(), ST);
                    d2d(c_slot_cs[r].as_mut_ptr(), c.cs[c.cur].as_ptr(), CS);
                }
            }
            // fused: one launch
            let ss: Vec<*mut f32> = f_slot_st.iter().map(|b| b.as_mut_ptr()).collect();
            let sc: Vec<*mut f32> = f_slot_cs.iter().map(|b| b.as_mut_ptr()).collect();
            let rc = unsafe {
                laiath_qwen4exp_gdn_core_rows(
                    x.as_ptr(), l.w_alpha.as_ptr(), l.w_beta.as_ptr(), qkv.as_ptr(), gate.as_ptr(), l.conv_w.as_ptr(),
                    l.ssm_a.as_ptr(), l.dt_bias.as_ptr(), l.ssm_norm.as_ptr(), f_cs[f_cur].as_ptr(),
                    f_cs[1 - f_cur].as_mut_ptr(), f_state.as_mut_ptr(), f_out.as_mut_ptr(), ss.as_ptr(), sc.as_ptr(),
                    NQK as i32, NV as i32, SK as i32, HID as i32, m as i32, scale, EPS)
            };
            assert_eq!(rc, 0, "fused rc");
            f_cur = 1 - f_cur;
            let (fo, co) = (down(&gpu, f_out.as_ptr(), m * VD), down(&gpu, c_out.as_ptr(), m * VD));
            let (fs, cst) = (down(&gpu, f_state.as_ptr(), ST), down(&gpu, c.state.as_ptr(), ST));
            let (fc, cc) = (down(&gpu, f_cs[f_cur].as_ptr(), CS), down(&gpu, c.cs[c.cur].as_ptr(), CS));
            let mut nd = ndiff(&fo, &co) + ndiff(&fs, &cst) + ndiff(&fc, &cc);
            for r in 0..m - 1 {
                nd += ndiff(&down(&gpu, f_slot_st[r].as_ptr(), ST), &down(&gpu, c_slot_st[r].as_ptr(), ST));
                nd += ndiff(&down(&gpu, f_slot_cs[r].as_ptr(), CS), &down(&gpu, c_slot_cs[r].as_ptr(), CS));
            }
            println!(
                "GDNF-ROW layer={li} window={w} m={m} out_ndiff={} state_ndiff={} conv_ndiff={} total_ndiff={nd}",
                ndiff(&fo, &co), ndiff(&fs, &cst), ndiff(&fc, &cc)
            );
            assert_eq!(nd, 0, "layer {li} window {w} m={m}: fused differs from the chain");
            // controls: the state moved, rows differ, out finite and non-zero
            assert_ne!(st_before, cst, "control: state did not move");
            assert!(fo.iter().all(|b| f32::from_bits(*b).is_finite()) && fo.iter().any(|&b| b != 0));
            if m > 1 {
                assert_ne!(fo[..VD], fo[VD..2 * VD], "control: rows 0 and 1 equal");
            }
            total += m;
        }
    }
    println!("GDNF-PASS rows={total} ndiff=0");
}

/// Stage probe (localizes a failure of `q4e_gdn_core_rows_equals_chain`): one row, the fused kernel's
/// intermediates (`laiath_qwen4exp_gdn_core_rows_probe`) against the chain's buffers after each launch:
/// alpha / beta raw projections, g, sigmoid(beta), the conv + SiLU output.
#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q4e_gdn_core_rows_stage_probe() {
    use laiath_kernels::qwen4exp_gdn::laiath_qwen4exp_gdn_core_rows_probe;
    let gpu = GpuDevice::init().expect("GPU init");
    let l = layer(&gpu, 0x51);
    let cs0 = f32s(CS, 1.5, 0x5B);
    let st0 = f32s(ST, 0.05, 0x58);
    let x = up(&gpu, &f32s(HID, 2.0, 0x61));
    let qkv = up(&gpu, &f32s(QKV, 4.0, 0x62));
    let gate = up(&gpu, &f32s(VD, 12.0, 0x63));
    // chain stages
    let (alpha, beta, conv_out, csn) = (zeros(&gpu, NV), zeros(&gpu, NV), zeros(&gpu, QKV), zeros(&gpu, CS));
    let cs = up(&gpu, &cs0);
    unsafe {
        assert_eq!(laiath_bf16w_matvec_f32io_m(l.w_alpha.as_ptr(), x.as_ptr(), alpha.as_mut_ptr(), 1, NV as i32, HID as i32), 0);
        assert_eq!(laiath_bf16w_matvec_f32io_m(l.w_beta.as_ptr(), x.as_ptr(), beta.as_mut_ptr(), 1, NV as i32, HID as i32), 0);
        assert_eq!(laiath_conv1d_decode_silu(cs.as_ptr(), qkv.as_ptr(), l.conv_w.as_ptr(), conv_out.as_mut_ptr(), csn.as_mut_ptr(), QKV as i32), 0);
    }
    let (a_raw, b_raw, conv) = (down(&gpu, alpha.as_ptr(), NV), down(&gpu, beta.as_ptr(), NV), down(&gpu, conv_out.as_ptr(), QKV));
    unsafe {
        assert_eq!(laiath_gdn_gate(alpha.as_ptr(), l.ssm_a.as_ptr(), l.dt_bias.as_ptr(), alpha.as_mut_ptr(), NV as i32, NV as i32), 0);
        assert_eq!(laiath_esimd_sigmoid_mode(beta.as_ptr(), beta.as_mut_ptr(), NV as i32, 0), 0);
    }
    let (g, bs) = (down(&gpu, alpha.as_ptr(), NV), down(&gpu, beta.as_ptr(), NV));
    // fused probe
    let dbg = zeros(&gpu, 4 * NV + QKV);
    let (fcs, fcsn, fst, fout) = (up(&gpu, &cs0), zeros(&gpu, CS), up(&gpu, &st0), zeros(&gpu, VD));
    let rc = unsafe {
        laiath_qwen4exp_gdn_core_rows_probe(
            x.as_ptr(), l.w_alpha.as_ptr(), l.w_beta.as_ptr(), qkv.as_ptr(), gate.as_ptr(), l.conv_w.as_ptr(),
            l.ssm_a.as_ptr(), l.dt_bias.as_ptr(), l.ssm_norm.as_ptr(), fcs.as_ptr(), fcsn.as_mut_ptr(), fst.as_mut_ptr(),
            fout.as_mut_ptr(), std::ptr::null(), std::ptr::null(), NQK as i32, NV as i32, SK as i32, HID as i32, 1,
            1.0 / (SK as f32).sqrt(), EPS, dbg.as_mut_ptr())
    };
    assert_eq!(rc, 0);
    let d = down(&gpu, dbg.as_ptr(), 4 * NV + QKV);
    let col = |j: usize| -> Vec<u32> { (0..NV).map(|h| d[4 * h + j]).collect() };
    let show = |name: &str, f: &[u32], c: &[u32]| -> usize {
        let n = ndiff(f, c);
        let first: Vec<String> = f.iter().zip(c).enumerate().filter(|(_, (a, b))| a != b).take(4)
            .map(|(i, (a, b))| format!("[{i}] fused={:e} chain={:e}", f32::from_bits(*a), f32::from_bits(*b))).collect();
        println!("GDNF-PROBE {name} ndiff={n}/{} {}", f.len(), first.join(" "));
        n
    };
    let n = show("alpha_raw", &col(0), &a_raw) + show("beta_raw", &col(1), &b_raw) + show("g", &col(2), &g)
        + show("sigmoid_beta", &col(3), &bs) + show("conv_q", &d[4 * NV..4 * NV + 2048], &conv[..2048])
        + show("conv_k", &d[4 * NV + 2048..4 * NV + 4096], &conv[2048..4096])
        + show("conv_v", &d[4 * NV + 4096..4 * NV + QKV], &conv[4096..]);
    assert_eq!(n, 0, "stage probe: fused intermediates differ from the chain");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q4e_esimd_sigmoid_wide_equals_legacy() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x5161u64;
    let mut special = vec![0.0f32, -0.0, 1e-30, -1e-30, 1e-8, -1e-8, 88.0, -88.0, 104.0, -104.0, 1e30, -1e30,
        f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY, 20.0, -20.0, 0.5, -0.5];
    let mut ncase = 0usize;
    for &n in &[1usize, 2, 3, 47, 48, 63, 64, 65, 96, 127, 128, 144, 191, 240, 1000, 6144, 6161, 65536 + 37] {
        let mut v: Vec<f32> = (0..n).map(|i| {
            let r = unit(&mut s);
            match i % 4 { 0 => r * 3.0, 1 => r * 30.0, 2 => r * 120.0, _ => r * 1e-3 }
        }).collect();
        for (i, sp) in special.iter().enumerate().take(n) {
            v[(i * 7919) % n] = *sp;
        }
        let x = up(&gpu, &v);
        let (a, b, d) = (zeros(&gpu, n), zeros(&gpu, n), zeros(&gpu, n));
        unsafe {
            assert_eq!(laiath_esimd_sigmoid_mode(x.as_ptr(), a.as_mut_ptr(), n as i32, 0), 0);
            assert_eq!(laiath_esimd_sigmoid_mode(x.as_ptr(), b.as_mut_ptr(), n as i32, 1), 0);
            assert_eq!(laiath_esimd_sigmoid(x.as_ptr(), d.as_mut_ptr(), n as i32), 0);
        }
        let (ra, rb, rd) = (down(&gpu, a.as_ptr(), n), down(&gpu, b.as_ptr(), n), down(&gpu, d.as_ptr(), n));
        println!("SIGW n={n} wide_vs_legacy_ndiff={} default_vs_wide_ndiff={}", ndiff(&ra, &rb), ndiff(&rd, &rb));
        assert_eq!(ndiff(&ra, &rb), 0, "n={n}: wide tail differs from the legacy launch");
        assert_eq!(ndiff(&rd, &rb), 0, "n={n}: default entry is not the wide shape");
        // in place (dst == x), the engine's beta usage
        let xi = up(&gpu, &v);
        unsafe { assert_eq!(laiath_esimd_sigmoid_mode(xi.as_ptr(), xi.as_mut_ptr(), n as i32, 1), 0) };
        assert_eq!(ndiff(&down(&gpu, xi.as_ptr(), n), &ra), 0, "n={n}: in-place wide differs");
        ncase += 1;
        special.rotate_left(1);
    }
    let x = up(&gpu, &[1.0f32; 4]);
    assert_eq!(unsafe { laiath_esimd_sigmoid_mode(x.as_ptr(), x.as_mut_ptr(), 4, 2) }, -4);
    println!("SIGW-PASS cases={ncase}");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
    model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn q4e_gdn_core_rows_contract() {
    let gpu = GpuDevice::init().expect("GPU init");
    let l = layer(&gpu, 0x77);
    let (x, qkv, gate) = (zeros(&gpu, 5 * HID), zeros(&gpu, 5 * QKV), zeros(&gpu, 5 * VD));
    let (cs, csn, st, out) = (zeros(&gpu, CS), zeros(&gpu, CS), zeros(&gpu, ST), zeros(&gpu, 5 * VD));
    let call = |xp: *const f32, csn_p: *mut f32, out_p: *mut f32, slots: Option<(&[*mut f32], &[*mut f32])>,
                nv: i32, hid: i32, m: i32| -> i32 {
        let (ss, sc) = slots.map(|(a, b)| (a.as_ptr(), b.as_ptr())).unwrap_or((std::ptr::null(), std::ptr::null()));
        unsafe {
            laiath_qwen4exp_gdn_core_rows(
                xp, l.w_alpha.as_ptr(), l.w_beta.as_ptr(), qkv.as_ptr(), gate.as_ptr(), l.conv_w.as_ptr(),
                l.ssm_a.as_ptr(), l.dt_bias.as_ptr(), l.ssm_norm.as_ptr(), cs.as_ptr(), csn_p, st.as_mut_ptr(), out_p,
                ss, sc, NQK as i32, nv, SK as i32, hid, m, 0.088, EPS)
        }
    };
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, HID as i32, 3), 0, "valid call");
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, HID as i32, 0), -4, "m = 0");
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, HID as i32, 6), -4, "m = 6");
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), None, 32, HID as i32, 1), -4, "n_v_heads");
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, 2048, 1), -4, "hidden");
    assert_eq!(call(std::ptr::null(), csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, HID as i32, 1), -4, "null x");
    assert_eq!(call(unsafe { x.as_ptr().add(1) }, csn.as_mut_ptr(), out.as_mut_ptr(), None, NV as i32, HID as i32, 1), -4, "misaligned x");
    assert_eq!(call(x.as_ptr(), cs.as_ptr() as *mut f32, out.as_mut_ptr(), None, NV as i32, HID as i32, 1), -4, "conv in place");
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), qkv.as_ptr() as *mut f32, None, NV as i32, HID as i32, 1), -4, "out over qkv");
    let s1 = zeros(&gpu, ST);
    let c1 = zeros(&gpu, CS);
    let ok_s = [s1.as_mut_ptr()];
    let ok_c = [c1.as_mut_ptr()];
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), Some((&ok_s, &ok_c)), NV as i32, HID as i32, 2), 0, "slots");
    let bad_s = [st.as_mut_ptr()];
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), Some((&bad_s, &ok_c)), NV as i32, HID as i32, 2), -4, "slot over state");
    let null_s = [std::ptr::null_mut()];
    assert_eq!(call(x.as_ptr(), csn.as_mut_ptr(), out.as_mut_ptr(), Some((&null_s, &ok_c)), NV as i32, HID as i32, 2), -4, "null slot");
    gpu.sync();
    println!("GDNF-CONTRACT-PASS");
}
