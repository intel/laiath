// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB1: the session-free m-row kernels raised to `1..=BATCH_ROWS_MAX` (80) rows, plus the new
//! `laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows` (m <= 16 rows, one shared Q4 shadow).
//!
//! `batch_rows_bitident`: for every kernel and every R in {1, 2, 3, 5, 6, 8, 12, 16, 24, 40, 80} (the draft head:
//! R <= 16), ONE call over R rows; row r of every output equals the m = 1 call on row r bitwise:
//!  - `laiath_qwen4moe_q8_0_mrow` (3 matrices) vs the M=1 aosparity matvec per matrix and row (the kernel's
//!    contract), and the entry's own m = 1 call;
//!  - `laiath_qwen4moe_gdn_inproj_rows` (real Q8_0 weights of the first GDN layer of `LAIATH_Q4M_GGUF`) vs
//!    `laiath_qwen4moe_gdn_inproj_decode` per row;
//!  - `laiath_qwen4moe_lm_head_rows_q8_0` logits + argmax vs its m = 1 call per row;
//!  - `laiath_qwen4moe_q5k_mrow` (3 matrices) vs its m = 1 call per row;
//!  - `laiath_qwen4moe_router_gate_rows`, `laiath_qwen4moe_mtp_cat_rows` vs their m = 1 calls per row;
//!    `laiath_qwen4moe_rows_bcast_f32` vs the host copy;
//!  - `laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows` argmax[j] vs the one-row call on row j.
//! Every batched call is checked to raise `laiath_kernels::submit_count()` by its fixed per-call submission count
//! (1; lm_head 2: rows pass + finalize; draft head 4: coarse, max, rescore, finalize), the same at every R
//! (DA-13: no loop over rows / row tiles around a submit).
//!
//! `r2r_qwen4moe_batch_rows`: each kernel at R = 80 and R = 12 (draft head 16 and 12) run twice on output buffers
//! that are never cleared between runs; outputs bitwise equal (`tests/r2r_util.rs`).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_batch_rows_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_gdn_inproj_decode, laiath_qwen4moe_gdn_inproj_rows, BATCH_ROWS_MAX, GDN_INPROJ_ROWS_M_MAX,
};
use laiath_kernels::qwen4moe_lm_head::{
    draft_subset_q4_len, laiath_qwen4moe_draft_head_subset_q4r_q8_0, laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows,
    laiath_qwen4moe_draft_subset_q4_build, laiath_qwen4moe_lm_head_rows_q8_0, DRAFT_HEAD_ROWS_M_MAX,
    LM_HEAD_ROWS_M_MAX,
};
use laiath_kernels::qwen4moe_mtp_rows::{
    laiath_qwen4moe_mtp_cat_rows, laiath_qwen4moe_q5k_mrow, laiath_qwen4moe_router_gate_rows,
    laiath_qwen4moe_rows_bcast_f32, Q5kMrowMat, MTP_ROWS_M_MAX, Q5K_MROW_M_MAX, Q5K_MROW_ROWS_MAX,
};
use laiath_kernels::qwen4moe_q8_mrow::{laiath_qwen4moe_q8_0_mrow, Q8MrowMat, Q8_MROW_M_MAX};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const RS: [usize; 11] = [1, 2, 3, 5, 6, 8, 12, 16, 24, 40, 80];
const RMAX: usize = 80;
const HID: usize = 2048;
const Q8_BLK: usize = 34;
const DT_Q8_0: u32 = 8;

/// The two tests share the process-wide submit counter: run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unit(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn rd<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}
fn nan_fill(b: &DeviceBuffer<f32>, n: usize) {
    b.copy_from_host(&vec![f32::NAN; n]).unwrap();
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Activation rows: row t scaled differently, some exact zeros and large values.
fn x_rows(rows: usize, ncols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..rows * ncols)
        .map(|i| {
            let u = unit(&mut s) - 0.5;
            let t = i / ncols;
            if i % 211 == 7 { 0.0 } else if i % 503 == 11 { 40.0 * u } else { u * (1.0 + (t % 7) as f32) }
        })
        .collect()
}

/// One call's submission count: `f` returns the kernel rc (must be 0), the counter must rise by `want`.
fn counted(name: &str, r: usize, want: u64, f: impl FnOnce() -> i32) {
    let c0 = submit_count();
    let rc = f();
    let c1 = submit_count();
    assert_eq!(rc, 0, "{name} R={r}: rc");
    assert_eq!(c1 - c0, want, "{name} R={r}: submit_count delta");
}

fn cmp(name: &str, r: usize, row: usize, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    if bits(got) != bits(want) {
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{name} R={r} row={row}: element {i} got {} want {}", got[i], want[i]);
    }
}

// ---------------------------------------------------------------- Q8_0 SOA weights (synthetic)
struct Q8W {
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
}
fn q8_synth(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Q8W {
    let mut s = seed;
    let bpr = ncols / 32;
    let sc: Vec<u16> = (0..nrows * bpr)
        .map(|i| {
            let mut d = 10f32.powf(-3.7 + 1.7 * unit(&mut s));
            if i % 97 == 5 {
                d = -d;
            }
            if i == 3 {
                d = 0.0;
            }
            half::f16::from_f32(d).to_bits()
        })
        .collect();
    let va: Vec<i8> = (0..nrows * ncols).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
    Q8W { sc: up(gpu, &sc), va: up(gpu, &va) }
}

// ---------------------------------------------------------------- Q5_K SOA weights (synthetic)
struct Q5W {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    nrows: usize,
}
fn q5_synth(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Q5W {
    let mut s = seed;
    let nb = nrows * ncols / 256;
    let f16 = |s: &mut u64, lo: f32, span: f32| half::f16::from_f32(10f32.powf(lo + span * unit(s))).to_bits();
    let d: Vec<u16> = (0..nb).map(|i| if i == 3 { 0 } else { f16(&mut s, -3.5, 1.5) }).collect();
    let dmin: Vec<u16> = (0..nb).map(|_| f16(&mut s, -4.0, 1.5)).collect();
    let by = |s: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| (lcg(s) >> 56) as u8).collect() };
    let sc = by(&mut s, nb * 12);
    let qh = by(&mut s, nb * 32);
    let qs = by(&mut s, nb * 128);
    Q5W { d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &sc), qh: up(gpu, &qh), qs: up(gpu, &qs), nrows }
}
fn q5_mat(w: &Q5W, out: *mut f32) -> Q5kMrowMat {
    Q5kMrowMat {
        d: w.d.as_ptr() as *const u8, dmin: w.dmin.as_ptr() as *const u8, sc: w.sc.as_ptr(), qh: w.qh.as_ptr(),
        qs: w.qs.as_ptr(), out, nrows: w.nrows as i32,
    }
}

// ---------------------------------------------------------------- GGUF GDN in-proj weights (first GDN layer)
struct Gdn {
    qkv: (DeviceBuffer<u8>, DeviceBuffer<u8>),
    gate: (DeviceBuffer<u8>, DeviceBuffer<u8>),
    alpha: (DeviceBuffer<u8>, DeviceBuffer<u8>),
    beta: (DeviceBuffer<u8>, DeviceBuffer<u8>),
}
const N_Q: usize = 8192;
const N_G: usize = 4096;
const N_AB: usize = 32;

fn read_raw(gguf: &GgufFile, name: &str, nbytes: usize) -> (u32, Vec<u8>) {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    (t.dtype, b)
}
fn soa(gpu: &GpuDevice, b: &[u8]) -> (DeviceBuffer<u8>, DeviceBuffer<u8>) {
    let mut sc = Vec::new();
    let mut va = Vec::new();
    for blk in b.chunks_exact(Q8_BLK) {
        sc.extend_from_slice(&blk[..2]);
        va.extend_from_slice(&blk[2..]);
    }
    (up(gpu, &sc), up(gpu, &va))
}
fn load_gdn(gpu: &GpuDevice) -> Gdn {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let l = (0..64)
        .find(|l| gguf.tensor_info(&format!("blk.{l}.attn_qkv_gate.weight")).is_some())
        .expect("no GDN layer in the GGUF");
    let rb = HID / 32 * Q8_BLK;
    let (dt, qg) = read_raw(&gguf, &format!("blk.{l}.attn_qkv_gate.weight"), (N_Q + N_G) * rb);
    assert_eq!(dt, DT_Q8_0, "attn_qkv_gate dtype");
    let (dt, ba) = read_raw(&gguf, &format!("blk.{l}.ssm_beta_alpha.weight"), 2 * N_AB * rb);
    assert_eq!(dt, DT_Q8_0, "ssm_beta_alpha dtype");
    println!("BATCH-ROWS gdn layer={l} ({path})");
    Gdn {
        qkv: soa(gpu, &qg[..N_Q * rb]),
        gate: soa(gpu, &qg[N_Q * rb..]),
        beta: soa(gpu, &ba[..N_AB * rb]),
        alpha: soa(gpu, &ba[N_AB * rb..]),
    }
}
fn s16(b: &DeviceBuffer<u8>) -> *const u16 {
    b.as_ptr() as *const u16
}
fn v8(b: &DeviceBuffer<u8>) -> *const i8 {
    b.as_ptr() as *const i8
}

// ---------------------------------------------------------------- fixtures shared by both tests
const Q8_NR: [usize; 3] = [1024, 256, 512];
const LMH_NROWS: usize = 20003; // not a multiple of 4 / 8: tail work-items
const Q5_NC: usize = 4096;
const Q5_NR: [usize; 3] = [96, 64, 40];
const RG_N0: usize = 64;
const RG_N1: usize = 1;
const HC: usize = 4;
const BC_W: usize = 512;
const BC_REP: usize = 3;
const DH_NROWS: usize = 24000;
const DH_NLO: usize = 16384;
const DH_HILO: usize = 23900;
const DH_TAU: f32 = 2.0;

struct Fix {
    gpu: GpuDevice,
    x: DeviceBuffer<f32>,       // [80, 2048]
    x5: DeviceBuffer<f32>,      // [80, 4096] (q5k)
    q8: Vec<Q8W>,
    q8_out: Vec<DeviceBuffer<f32>>, // [80, nrows_i]
    q8_ref: Vec<DeviceBuffer<f32>>,
    gdn: Gdn,
    gdn_out: [DeviceBuffer<f32>; 4], // qkv, alpha, beta, gate [80, n]
    gdn_ref: [DeviceBuffer<f32>; 4],
    lmh: Q8W,
    lmh_logits: DeviceBuffer<f32>, // [80, LMH_NROWS]
    lmh_am: DeviceBuffer<i32>,
    lmh_ref: DeviceBuffer<f32>,
    lmh_ref_am: DeviceBuffer<i32>,
    q5: Vec<Q5W>,
    q5_out: Vec<DeviceBuffer<f32>>,
    q5_ref: Vec<DeviceBuffer<f32>>,
    rg_w0: DeviceBuffer<f32>,
    rg_w1: DeviceBuffer<f32>,
    rg_out: [DeviceBuffer<f32>; 2],
    rg_ref: [DeviceBuffer<f32>; 2],
    enorm: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,       // [80 * HC, 2048]
    cat: DeviceBuffer<f32>,      // [80 * HC, 4096]
    cat_ref: DeviceBuffer<f32>,
    bc_src: Vec<f32>,
    bc_src_d: DeviceBuffer<f32>, // [ceil(80/3), BC_W]
    bc_dst: DeviceBuffer<f32>,   // [80, BC_W]
    dh_q4: DeviceBuffer<u8>,
    dh_d4: DeviceBuffer<u16>,
    dh: Q8W,
    dh_am: DeviceBuffer<i32>,
    dh_ref_am: DeviceBuffer<i32>,
}

fn fixture() -> Fix {
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(BATCH_ROWS_MAX, RMAX);
    for (name, cap) in [
        ("Q8_MROW_M_MAX", Q8_MROW_M_MAX), ("GDN_INPROJ_ROWS_M_MAX", GDN_INPROJ_ROWS_M_MAX),
        ("LM_HEAD_ROWS_M_MAX", LM_HEAD_ROWS_M_MAX), ("Q5K_MROW_M_MAX", Q5K_MROW_M_MAX), ("MTP_ROWS_M_MAX", MTP_ROWS_M_MAX),
    ] {
        assert_eq!(cap, RMAX, "{name}");
    }
    assert_eq!(DRAFT_HEAD_ROWS_M_MAX, 16);
    let x = up(&gpu, &x_rows(RMAX, HID, 0x51));
    let x5 = up(&gpu, &x_rows(RMAX, Q5_NC, 0x52));
    let q8: Vec<Q8W> = Q8_NR.iter().enumerate().map(|(i, &n)| q8_synth(&gpu, n, HID, 0x100 + i as u64)).collect();
    let q8_out = Q8_NR.iter().map(|&n| gpu.alloc::<f32>(RMAX * n).unwrap()).collect();
    let q8_ref = Q8_NR.iter().map(|&n| gpu.alloc::<f32>(RMAX * n).unwrap()).collect();
    let gdn = load_gdn(&gpu);
    let gn = [N_Q, N_AB, N_AB, N_G];
    let gdn_out = gn.map(|n| gpu.alloc::<f32>(RMAX * n).unwrap());
    let gdn_ref = gn.map(|n| gpu.alloc::<f32>(RMAX * n).unwrap());
    let lmh = q8_synth(&gpu, LMH_NROWS, HID, 0x200);
    let q5: Vec<Q5W> = Q5_NR.iter().enumerate().map(|(i, &n)| q5_synth(&gpu, n, Q5_NC, 0x300 + i as u64)).collect();
    let mut s = 0x400u64;
    let rg_w0: Vec<f32> = (0..RG_N0 * HID).map(|_| unit(&mut s) - 0.5).collect();
    let rg_w1: Vec<f32> = (0..RG_N1 * HID).map(|_| unit(&mut s) - 0.5).collect();
    let enorm: Vec<f32> = (0..HID).map(|_| 0.5 + unit(&mut s)).collect();
    let nbc = RMAX.div_ceil(BC_REP);
    let bc_src: Vec<f32> = (0..nbc * BC_W).map(|_| unit(&mut s)).collect();
    // draft head: subset weight + its shadow
    let dh = q8_synth(&gpu, DH_NROWS, HID, 0x500);
    let (n4, nd) = draft_subset_q4_len(DH_NLO + DH_NROWS - DH_HILO, HID);
    let dh_q4 = gpu.alloc::<u8>(n4).unwrap();
    let dh_d4 = gpu.alloc::<u16>(nd).unwrap();
    let rc = unsafe {
        laiath_qwen4moe_draft_subset_q4_build(dh.sc.as_ptr(), dh.va.as_ptr(), dh_q4.as_mut_ptr(), dh_d4.as_mut_ptr(),
            DH_NROWS as i32, HID as i32, DH_NLO as i32, DH_HILO as i32)
    };
    assert_eq!(rc, 0, "shadow build");
    Fix {
        q8_out, q8_ref, gdn, gdn_out, gdn_ref,
        lmh_logits: gpu.alloc::<f32>(RMAX * LMH_NROWS).unwrap(),
        lmh_am: gpu.alloc::<i32>(RMAX).unwrap(),
        lmh_ref: gpu.alloc::<f32>(RMAX * LMH_NROWS).unwrap(),
        lmh_ref_am: gpu.alloc::<i32>(RMAX).unwrap(),
        lmh,
        q5_out: Q5_NR.iter().map(|&n| gpu.alloc::<f32>(RMAX * n).unwrap()).collect(),
        q5_ref: Q5_NR.iter().map(|&n| gpu.alloc::<f32>(RMAX * n).unwrap()).collect(),
        q5,
        rg_w0: up(&gpu, &rg_w0),
        rg_w1: up(&gpu, &rg_w1),
        rg_out: [gpu.alloc::<f32>(RMAX * RG_N0).unwrap(), gpu.alloc::<f32>(RMAX * RG_N1).unwrap()],
        rg_ref: [gpu.alloc::<f32>(RMAX * RG_N0).unwrap(), gpu.alloc::<f32>(RMAX * RG_N1).unwrap()],
        enorm: up(&gpu, &enorm),
        xn: up(&gpu, &x_rows(RMAX * HC, HID, 0x53)),
        cat: gpu.alloc::<f32>(RMAX * HC * 2 * HID).unwrap(),
        cat_ref: gpu.alloc::<f32>(RMAX * HC * 2 * HID).unwrap(),
        bc_src_d: up(&gpu, &bc_src),
        bc_src,
        bc_dst: gpu.alloc::<f32>(RMAX * BC_W).unwrap(),
        dh_q4, dh_d4, dh,
        dh_am: gpu.alloc::<i32>(16).unwrap(),
        dh_ref_am: gpu.alloc::<i32>(16).unwrap(),
        x, x5, q8, gpu,
    }
}

// ---------------------------------------------------------------- batched calls (one call each)
fn q8_mats(f: &Fix, outs: &[DeviceBuffer<f32>]) -> [Q8MrowMat; 3] {
    let mut m = [Q8MrowMat::NONE; 3];
    for i in 0..3 {
        m[i] = Q8MrowMat { sc: f.q8[i].sc.as_ptr(), va: f.q8[i].va.as_ptr(), out: outs[i].as_mut_ptr(), nrows: Q8_NR[i] as i32 };
    }
    m
}
fn call_q8(f: &Fix, r: usize) -> i32 {
    unsafe { laiath_qwen4moe_q8_0_mrow(q8_mats(f, &f.q8_out), f.x.as_ptr(), HID as i32, r as i32) }
}
fn call_gdn(f: &Fix, r: usize, x: *const f32, out: &[DeviceBuffer<f32>; 4]) -> i32 {
    let g = &f.gdn;
    unsafe {
        laiath_qwen4moe_gdn_inproj_rows(x, s16(&g.qkv.0), v8(&g.qkv.1), s16(&g.alpha.0), v8(&g.alpha.1),
            s16(&g.beta.0), v8(&g.beta.1), s16(&g.gate.0), v8(&g.gate.1),
            out[0].as_mut_ptr(), out[1].as_mut_ptr(), out[2].as_mut_ptr(), out[3].as_mut_ptr(),
            r as i32, N_Q as i32, N_AB as i32, N_G as i32, HID as i32)
    }
}
fn call_lmh(f: &Fix, r: usize, x: *const f32, logits: *mut f32, am: *mut i32) -> i32 {
    unsafe { laiath_qwen4moe_lm_head_rows_q8_0(f.lmh.sc.as_ptr(), f.lmh.va.as_ptr(), x, logits, am, LMH_NROWS as i32, HID as i32, r as i32) }
}
fn call_q5(f: &Fix, r: usize, x: *const f32, outs: &[*mut f32; 3]) -> i32 {
    let mats = [q5_mat(&f.q5[0], outs[0]), q5_mat(&f.q5[1], outs[1]), q5_mat(&f.q5[2], outs[2])];
    unsafe { laiath_qwen4moe_q5k_mrow(mats, x, Q5_NC as i32, r as i32) }
}
fn call_rg(f: &Fix, r: usize, x: *const f32, o0: *mut f32, o1: *mut f32) -> i32 {
    unsafe { laiath_qwen4moe_router_gate_rows(f.rg_w0.as_ptr(), o0, RG_N0 as i32, f.rg_w1.as_ptr(), o1, RG_N1 as i32, x, r as i32, HID as i32) }
}
fn call_cat(f: &Fix, r: usize, e: *const f32, xn: *const f32, cat: *mut f32) -> i32 {
    unsafe { laiath_qwen4moe_mtp_cat_rows(e, f.enorm.as_ptr(), xn, cat, r as i32, HC as i32, HID as i32, 1e-6) }
}
fn call_bc(f: &Fix, r: usize) -> i32 {
    unsafe { laiath_qwen4moe_rows_bcast_f32(f.bc_dst.as_mut_ptr(), f.bc_src_d.as_ptr(), r as i32, BC_REP as i32, BC_W as i32) }
}
fn call_dh(f: &Fix, r: usize, x: *const f32, am: *mut i32) -> i32 {
    unsafe {
        laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(f.dh.sc.as_ptr(), f.dh.va.as_ptr(), f.dh_q4.as_ptr(), f.dh_d4.as_ptr(),
            x, am, DH_NROWS as i32, HID as i32, DH_NLO as i32, DH_HILO as i32, DH_TAU, r as i32)
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_rows_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let gpu = &f.gpu;
    let xp = |t: usize| unsafe { f.x.as_ptr().add(t * HID) };
    let x5p = |t: usize| unsafe { f.x5.as_ptr().add(t * Q5_NC) };

    // References that do not depend on R: the m = 1 call on each row (computed once for all 80 rows).
    for t in 0..RMAX {
        for i in 0..3 {
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(f.q8[i].sc.as_ptr() as *const u8,
                    f.q8[i].va.as_ptr() as *const u8, xp(t), f.q8_ref[i].as_mut_ptr().add(t * Q8_NR[i]), Q8_NR[i] as i32, HID as i32)
            };
            assert_eq!(rc, 0);
        }
        let g = &f.gdn;
        let o = &f.gdn_ref;
        let rc = unsafe {
            laiath_qwen4moe_gdn_inproj_decode(xp(t), s16(&g.qkv.0), v8(&g.qkv.1), s16(&g.alpha.0), v8(&g.alpha.1),
                s16(&g.beta.0), v8(&g.beta.1), s16(&g.gate.0), v8(&g.gate.1),
                o[0].as_mut_ptr().add(t * N_Q), o[1].as_mut_ptr().add(t * N_AB), o[2].as_mut_ptr().add(t * N_AB),
                o[3].as_mut_ptr().add(t * N_G), N_Q as i32, N_AB as i32, N_G as i32, HID as i32)
        };
        assert_eq!(rc, 0);
        assert_eq!(call_lmh(&f, 1, xp(t), unsafe { f.lmh_ref.as_mut_ptr().add(t * LMH_NROWS) }, unsafe { f.lmh_ref_am.as_mut_ptr().add(t) }), 0);
        let o5 = [0, 1, 2].map(|i| unsafe { f.q5_ref[i].as_mut_ptr().add(t * Q5_NR[i]) });
        assert_eq!(call_q5(&f, 1, x5p(t), &o5), 0);
        assert_eq!(call_rg(&f, 1, xp(t), unsafe { f.rg_ref[0].as_mut_ptr().add(t * RG_N0) }, unsafe { f.rg_ref[1].as_mut_ptr().add(t * RG_N1) }), 0);
        assert_eq!(call_cat(&f, 1, xp(t), unsafe { f.xn.as_ptr().add(t * HC * HID) }, unsafe { f.cat_ref.as_mut_ptr().add(t * HC * 2 * HID) }), 0);
        if t < 16 {
            let rc = unsafe {
                laiath_qwen4moe_draft_head_subset_q4r_q8_0(f.dh.sc.as_ptr(), f.dh.va.as_ptr(), f.dh_q4.as_ptr(), f.dh_d4.as_ptr(),
                    xp(t), f.dh_ref_am.as_mut_ptr().add(t), DH_NROWS as i32, HID as i32, DH_NLO as i32, DH_HILO as i32, DH_TAU)
            };
            assert_eq!(rc, 0);
        }
    }
    gpu.sync();
    let q8_ref: Vec<Vec<f32>> = (0..3).map(|i| rd(&f.q8_ref[i], RMAX * Q8_NR[i])).collect();
    let gn = [N_Q, N_AB, N_AB, N_G];
    let gdn_ref: Vec<Vec<f32>> = (0..4).map(|i| rd(&f.gdn_ref[i], RMAX * gn[i])).collect();
    let lmh_ref = rd(&f.lmh_ref, RMAX * LMH_NROWS);
    let lmh_ref_am = rd(&f.lmh_ref_am, RMAX);
    let q5_ref: Vec<Vec<f32>> = (0..3).map(|i| rd(&f.q5_ref[i], RMAX * Q5_NR[i])).collect();
    let rg_ref = [rd(&f.rg_ref[0], RMAX * RG_N0), rd(&f.rg_ref[1], RMAX * RG_N1)];
    let cat_ref = rd(&f.cat_ref, RMAX * HC * 2 * HID);
    let dh_ref_am = rd(&f.dh_ref_am, 16);
    // Non-vacuous: rows differ, the lm_head argmax is not constant.
    assert_ne!(bits(&q8_ref[0][..Q8_NR[0]]), bits(&q8_ref[0][Q8_NR[0]..2 * Q8_NR[0]]));
    println!("BATCH-ROWS lm_head argmax rows 0..8 = {:?}; draft argmax rows 0..16 = {:?}", &lmh_ref_am[..8], dh_ref_am);

    for &r in RS.iter() {
        // q8_0_mrow
        for i in 0..3 {
            nan_fill(&f.q8_out[i], RMAX * Q8_NR[i]);
        }
        counted("q8_0_mrow", r, 1, || call_q8(&f, r));
        for i in 0..3 {
            let got = rd(&f.q8_out[i], RMAX * Q8_NR[i]);
            for t in 0..r {
                let s = t * Q8_NR[i]..(t + 1) * Q8_NR[i];
                cmp(&format!("q8_0_mrow mat{i}"), r, t, &got[s.clone()], &q8_ref[i][s]);
            }
            assert!(got[r * Q8_NR[i]..].iter().all(|v| v.is_nan()), "q8_0_mrow R={r}: wrote past row R");
        }
        // gdn_inproj_rows
        for i in 0..4 {
            nan_fill(&f.gdn_out[i], RMAX * gn[i]);
        }
        counted("gdn_inproj_rows", r, 1, || call_gdn(&f, r, f.x.as_ptr(), &f.gdn_out));
        for i in 0..4 {
            let got = rd(&f.gdn_out[i], RMAX * gn[i]);
            for t in 0..r {
                let s = t * gn[i]..(t + 1) * gn[i];
                cmp(&format!("gdn_inproj_rows out{i}"), r, t, &got[s.clone()], &gdn_ref[i][s]);
            }
            assert!(got[r * gn[i]..].iter().all(|v| v.is_nan()), "gdn_inproj_rows R={r}: wrote past row R");
        }
        // lm_head_rows (logits + argmax)
        nan_fill(&f.lmh_logits, RMAX * LMH_NROWS);
        f.lmh_am.copy_from_host(&vec![-7i32; RMAX]).unwrap();
        // 3 submissions at every R: rows pass + the two-level argmax finalize (S1/perf, PR #323 672a645b2).
        counted("lm_head_rows_q8_0", r, 3, || call_lmh(&f, r, f.x.as_ptr(), f.lmh_logits.as_mut_ptr(), f.lmh_am.as_mut_ptr()));
        let got = rd(&f.lmh_logits, RMAX * LMH_NROWS);
        let am = rd(&f.lmh_am, RMAX);
        for t in 0..r {
            let s = t * LMH_NROWS..(t + 1) * LMH_NROWS;
            cmp("lm_head_rows logits", r, t, &got[s.clone()], &lmh_ref[s]);
            assert_eq!(am[t], lmh_ref_am[t], "lm_head_rows R={r} row={t}: argmax");
        }
        assert!(am[r..].iter().all(|&v| v == -7), "lm_head_rows R={r}: argmax past row R");
        // q5k_mrow
        for i in 0..3 {
            nan_fill(&f.q5_out[i], RMAX * Q5_NR[i]);
        }
        let o5 = [0, 1, 2].map(|i| f.q5_out[i].as_mut_ptr());
        counted("q5k_mrow", r, 1, || call_q5(&f, r, f.x5.as_ptr(), &o5));
        for i in 0..3 {
            let got = rd(&f.q5_out[i], RMAX * Q5_NR[i]);
            for t in 0..r {
                let s = t * Q5_NR[i]..(t + 1) * Q5_NR[i];
                cmp(&format!("q5k_mrow mat{i}"), r, t, &got[s.clone()], &q5_ref[i][s]);
            }
            assert!(got[r * Q5_NR[i]..].iter().all(|v| v.is_nan()), "q5k_mrow R={r}: wrote past row R");
        }
        // router_gate_rows
        nan_fill(&f.rg_out[0], RMAX * RG_N0);
        nan_fill(&f.rg_out[1], RMAX * RG_N1);
        counted("router_gate_rows", r, 1, || call_rg(&f, r, f.x.as_ptr(), f.rg_out[0].as_mut_ptr(), f.rg_out[1].as_mut_ptr()));
        for (k, n) in [(0, RG_N0), (1, RG_N1)] {
            let got = rd(&f.rg_out[k], RMAX * n);
            cmp(&format!("router_gate_rows out{k}"), r, 0, &got[..r * n], &rg_ref[k][..r * n]);
        }
        // mtp_cat_rows
        nan_fill(&f.cat, RMAX * HC * 2 * HID);
        counted("mtp_cat_rows", r, 1, || call_cat(&f, r, f.x.as_ptr(), f.xn.as_ptr(), f.cat.as_mut_ptr()));
        let got = rd(&f.cat, RMAX * HC * 2 * HID);
        let n = r * HC * 2 * HID;
        cmp("mtp_cat_rows", r, 0, &got[..n], &cat_ref[..n]);
        // rows_bcast_f32 vs the host copy
        nan_fill(&f.bc_dst, RMAX * BC_W);
        counted("rows_bcast_f32", r, 1, || call_bc(&f, r));
        let got = rd(&f.bc_dst, RMAX * BC_W);
        let want: Vec<f32> = (0..r * BC_W).map(|i| f.bc_src[(i / BC_W / BC_REP) * BC_W + i % BC_W]).collect();
        cmp("rows_bcast_f32", r, 0, &got[..r * BC_W], &want);
        // draft head subset rows (R <= 16)
        if r <= DRAFT_HEAD_ROWS_M_MAX {
            f.dh_am.copy_from_host(&vec![-7i32; 16]).unwrap();
            counted("draft_head_subset_q4r_q8_0_rows", r, 4, || call_dh(&f, r, f.x.as_ptr(), f.dh_am.as_mut_ptr()));
            let am = rd(&f.dh_am, 16);
            assert_eq!(&am[..r], &dh_ref_am[..r], "draft_head_subset_q4r_q8_0_rows R={r}: argmax");
            assert!(am[r..].iter().all(|&v| v == -7), "draft head R={r}: argmax past row R");
        }
        println!("BATCH-ROWS R={r} ok");
    }
    // m = 1 of the row-raised q8 entry equals the M=1 aosparity kernel too (covered: R = 1 above).
    // Bad arguments: R = 0 / 81 (draft head 17) are refused without a submission.
    let c0 = submit_count();
    assert_eq!(call_q8(&f, 81), -4);
    assert_eq!(call_gdn(&f, 81, f.x.as_ptr(), &f.gdn_out), -4);
    assert_eq!(call_lmh(&f, 81, f.x.as_ptr(), f.lmh_logits.as_mut_ptr(), f.lmh_am.as_mut_ptr()), -4);
    // q5k_mrow takes up to Q5K_MROW_ROWS_MAX (320) rows per launch since KB8 (gpu_qwen4moe_q5k_rows320_test).
    assert_eq!(call_q5(&f, Q5K_MROW_ROWS_MAX + 1, f.x5.as_ptr(), &[0, 1, 2].map(|i| f.q5_out[i].as_mut_ptr())), -4);
    assert_eq!(call_dh(&f, 17, f.x.as_ptr(), f.dh_am.as_mut_ptr()), -4);
    assert_eq!(call_dh(&f, 0, f.x.as_ptr(), f.dh_am.as_mut_ptr()), -4);
    assert_eq!(submit_count(), c0, "a refused call made a submission");
    println!("*** PASS batch_rows_bitident (R in {RS:?}; draft head R <= 16) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_rows() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let gn = [N_Q, N_AB, N_AB, N_G];
    for r in [80usize, 12] {
        // Output buffers are allocated once (fixture) and never cleared between the runs.
        assert_r2r_bitexact(2, || {
            assert_eq!(call_q8(&f, r), 0);
            (0..3).flat_map(|i| bytes_f32(&rd(&f.q8_out[i], r * Q8_NR[i]))).collect()
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_gdn(&f, r, f.x.as_ptr(), &f.gdn_out), 0);
            (0..4).flat_map(|i| bytes_f32(&rd(&f.gdn_out[i], r * gn[i]))).collect()
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_lmh(&f, r, f.x.as_ptr(), f.lmh_logits.as_mut_ptr(), f.lmh_am.as_mut_ptr()), 0);
            let mut v = bytes_f32(&rd(&f.lmh_logits, r * LMH_NROWS));
            v.extend(bytes_i32(&rd(&f.lmh_am, r)));
            v
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_q5(&f, r, f.x5.as_ptr(), &[0, 1, 2].map(|i| f.q5_out[i].as_mut_ptr())), 0);
            (0..3).flat_map(|i| bytes_f32(&rd(&f.q5_out[i], r * Q5_NR[i]))).collect()
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_rg(&f, r, f.x.as_ptr(), f.rg_out[0].as_mut_ptr(), f.rg_out[1].as_mut_ptr()), 0);
            let mut v = bytes_f32(&rd(&f.rg_out[0], r * RG_N0));
            v.extend(bytes_f32(&rd(&f.rg_out[1], r * RG_N1)));
            v
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_cat(&f, r, f.x.as_ptr(), f.xn.as_ptr(), f.cat.as_mut_ptr()), 0);
            bytes_f32(&rd(&f.cat, r * HC * 2 * HID))
        });
        assert_r2r_bitexact(2, || {
            assert_eq!(call_bc(&f, r), 0);
            bytes_f32(&rd(&f.bc_dst, r * BC_W))
        });
        let rd_ = if r == 80 { 16 } else { 12 };
        assert_r2r_bitexact(2, || {
            assert_eq!(call_dh(&f, rd_, f.x.as_ptr(), f.dh_am.as_mut_ptr()), 0);
            bytes_i32(&rd(&f.dh_am, rd_))
        });
        println!("R2R-BATCH-ROWS R={r} (draft head {rd_}) ok");
    }
    println!("*** PASS r2r_qwen4moe_batch_rows ***");
}
