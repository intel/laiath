// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-R6-QKV ULT (S1 perf r6, MiniCPM5-2B decode): `laiath_dequant_matvec_q4_k_soa_m1_qkv_seg` = Q + K (+ V) projections of one
//! layer in ONE launch. EXACT class: the entry runs Q on the q4kk K-split body (as the product's 2048x2048 call) and K/V on the
//! one-thread-per-row body (as the product's 256x2048 call), so every output word must equal the three separate product calls.
//!
//! Rows printed (the runner / stage greps them):
//!   SEG_EQ <kind> <tensor> n_bitdiff=0     seg launch vs the separate `laiath_dequant_matvec_q4_k_soa_aosparity` calls on the same inputs
//!   FIXTURE_EQ qkv_q / qkv_kv n_bitdiff=0  Q vs `fixtures/r6_base/q4k_2048x2048.f32`, K+V vs the K/V half of `qkv_seg.f32` (HEAD bytes)
//!   R2R ... n_bitdiff=0                    20 launches bit-identical
//!   REJECT <case> rc=<nonzero> untouched=1 gate rejections launch nothing (caller falls back to the separate calls)
//!   SELECTION fast_dispatch=1              a child process stderr carries `FAST_DISPATCH q4k_qkv_seg ... body=v2` (stale-build guard)
//!   NEG_CONTROL_FAILS=1                    one mutated byte of a fixture copy must differ from the kernel output in exactly 1 word
//!   CROSS_MODEL ...                        repo models whose Q4K tensors match the gate (C-R6-6)
//!
//! Run: cargo test --release --offline -p laiath-kernels --features sycl --test r6_qkv_seg_ult -- r6_qkv --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "fixtures/r6_base/r6_reader.rs"]
mod r6;

use laiath_kernels::dequant::{self, LaiathQ4kSeg};
use laiath_kernels::gpu::{DeviceBuffer as Db, GpuDevice};
use r6::r5;

struct W {
    d: Db<u16>,
    dmin: Db<u16>,
    sc: Db<u8>,
    qs: Db<u8>,
    rows: usize,
}

fn upload(gpu: &GpuDevice, i: &r5::Q4kInputs) -> W {
    let plane = i.d.len();
    let w = W {
        d: gpu.alloc::<u16>(plane).unwrap(),
        dmin: gpu.alloc::<u16>(plane).unwrap(),
        sc: gpu.alloc::<u8>(plane * 12).unwrap(),
        qs: gpu.alloc::<u8>(plane * 128).unwrap(),
        rows: i.nrows,
    };
    w.d.copy_from_host(&i.d).unwrap();
    w.dmin.copy_from_host(&i.dmin).unwrap();
    w.sc.copy_from_host(&i.sc).unwrap();
    w.qs.copy_from_host(&i.qs).unwrap();
    w
}

fn seg(w: &W, out: *mut f32) -> LaiathQ4kSeg {
    LaiathQ4kSeg { d: w.d.as_ptr() as *const u8, dmin: w.dmin.as_ptr() as *const u8, sc: w.sc.as_ptr(), qs: w.qs.as_ptr(), out, rows: w.rows as i32 }
}

const POISON: f32 = f32::from_bits(0x7fc0_dead);

fn out_buf(gpu: &GpuDevice, n: usize) -> Db<f32> {
    let b = gpu.alloc::<f32>(n).unwrap();
    b.copy_from_host(&vec![POISON; n]).unwrap();
    b
}

fn read(b: &Db<f32>, n: usize) -> Vec<u8> {
    let mut v = vec![0f32; n];
    b.copy_to_host(&mut v).unwrap();
    r6::f32_bytes(&v)
}

/// The product's separate m=1 call for one tensor.
fn separate(gpu: &GpuDevice, w: &W, x: *const f32, out: &Db<f32>) {
    let rc = unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
            w.d.as_ptr() as *const u8, w.dmin.as_ptr() as *const u8, w.sc.as_ptr(), w.qs.as_ptr(), x, out.as_mut_ptr(), w.rows as i32, 2048)
    };
    gpu.sync();
    assert_eq!(rc, 0, "separate call rc");
}

struct Set {
    wq: W,
    wk: W,
    wv: W,
    x: Db<f32>,
}

/// Same generators as `r6::run_qkv_seg` (the committed `qkv_seg.f32` fixture): Q = q4k_inputs(2048,2048), K = q4k_inputs(256,2048),
/// V = K with qs reversed, shared input = Q's input.
fn fixture_set(gpu: &GpuDevice) -> Set {
    let (q, k) = (r5::q4k_inputs(2048, 2048), r5::q4k_inputs(256, 2048));
    let mut v = r5::q4k_inputs(256, 2048);
    v.qs.reverse();
    let x = gpu.alloc::<f32>(2048).unwrap();
    x.copy_from_host(&q.input).unwrap();
    Set { wq: upload(gpu, &q), wk: upload(gpu, &k), wv: upload(gpu, &v), x }
}

/// A second, different set (shifted qs, scaled seeded input) so equality is not tied to one data pattern.
fn other_set(gpu: &GpuDevice) -> Set {
    let (mut q, mut k) = (r5::q4k_inputs(2048, 2048), r5::q4k_inputs(256, 2048));
    q.qs.rotate_left(777);
    q.sc.rotate_left(13);
    k.qs.rotate_left(5);
    k.d.reverse();
    let mut v = r5::q4k_inputs(256, 2048);
    v.dmin.reverse();
    v.sc.reverse();
    let x = gpu.alloc::<f32>(2048).unwrap();
    x.copy_from_host(&r6::seeded(0x77, 2048, 3.0)).unwrap();
    Set { wq: upload(gpu, &q), wk: upload(gpu, &k), wv: upload(gpu, &v), x }
}

/// Returns (q, k, v) bytes of the seg launch (v empty for the 2-segment layer kind).
fn run_seg(gpu: &GpuDevice, s: &Set, with_v: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (oq, ok, ov) = (out_buf(gpu, 2048), out_buf(gpu, 256), out_buf(gpu, 256));
    let mut segs = vec![seg(&s.wq, oq.as_mut_ptr()), seg(&s.wk, ok.as_mut_ptr())];
    if with_v {
        segs.push(seg(&s.wv, ov.as_mut_ptr()));
    }
    let rc = unsafe { dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(segs.as_ptr(), segs.len() as i32, s.x.as_ptr(), 2048) };
    gpu.sync();
    assert_eq!(rc, 0, "qkv seg rc={rc}");
    (read(&oq, 2048), read(&ok, 256), if with_v { read(&ov, 256) } else { Vec::new() })
}

fn run_separate(gpu: &GpuDevice, s: &Set) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (oq, ok, ov) = (out_buf(gpu, 2048), out_buf(gpu, 256), out_buf(gpu, 256));
    separate(gpu, &s.wq, s.x.as_ptr(), &oq);
    separate(gpu, &s.wk, s.x.as_ptr(), &ok);
    separate(gpu, &s.wv, s.x.as_ptr(), &ov);
    (read(&oq, 2048), read(&ok, 256), read(&ov, 256))
}

fn no_poison(b: &[u8]) -> bool {
    r6::bytes_f32(b).iter().all(|x| x.to_bits() != POISON.to_bits())
}

fn cross_model_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        println!("CROSS_MODEL qkv_seg=Q2048x2048+K/V256x2048(ncols 2048) models=MiniCPM5-2B(golden); the Qwen K3 entry laiath_dequant_matvec_q4_k_soa_m1_seg is untouched (fuse2a ULT) outside_golden=none")
    });
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_qkv_seg_equals_separate_both_layer_kinds() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    cross_model_once();
    assert_eq!(r6::verify_manifest(None), 0, "MANIFEST_VERIFY failed");
    for (name, s) in [("fixture", fixture_set(&gpu)), ("other", other_set(&gpu))] {
        let (sq, sk, sv) = run_separate(&gpu, &s);
        // layer kind A: V is Q4K -> Q + K + V in one launch
        let (gq, gk, gv) = run_seg(&gpu, &s, true);
        let (nq, nk, nv) = (r6::n_bitdiff(&sq, &gq, 4), r6::n_bitdiff(&sk, &gk, 4), r6::n_bitdiff(&sv, &gv, 4));
        println!("SEG_EQ {name} kind=QKV q n_bitdiff={nq} k n_bitdiff={nk} v n_bitdiff={nv}");
        assert!(no_poison(&gq) && no_poison(&gk) && no_poison(&gv), "{name}: output not fully written (poison left)");
        assert_eq!((nq, nk, nv), (0, 0, 0), "{name}: QKV seg differs from the separate calls");
        // layer kind B: V is Q6K -> Q + K only
        let (gq2, gk2, _) = run_seg(&gpu, &s, false);
        let (nq2, nk2) = (r6::n_bitdiff(&sq, &gq2, 4), r6::n_bitdiff(&sk, &gk2, 4));
        println!("SEG_EQ {name} kind=QK q n_bitdiff={nq2} k n_bitdiff={nk2}");
        assert!(no_poison(&gq2) && no_poison(&gk2), "{name}: QK output not fully written");
        assert_eq!((nq2, nk2), (0, 0), "{name}: QK seg differs from the separate calls");
        if name == "fixture" {
            // HEAD bytes: Q against the product 2048x2048 fixture, K and V against the K/V half of the committed qkv_seg fixture.
            let nfq = r6::fixture_eq("qkv_q", "q4k_2048x2048.f32", &gq, 4);
            let want = r6::read_bytes("qkv_seg.f32").expect("qkv_seg.f32 fixture");
            let mut kv = gk.clone();
            kv.extend_from_slice(&gv);
            let nfk = r6::n_bitdiff(&want[2048 * 4..], &kv, 4);
            println!("FIXTURE_EQ qkv_kv n_bitdiff={nfk}");
            assert_eq!((nfq, nfk), (0, 0), "FIXTURE_EQ against the HEAD bytes");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_qkv_seg_r2r_repeat() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let s = other_set(&gpu);
    let first = run_seg(&gpu, &s, true);
    let mut worst = 0usize;
    for _ in 0..20 {
        let r = run_seg(&gpu, &s, true);
        worst += r6::n_bitdiff(&first.0, &r.0, 4) + r6::n_bitdiff(&first.1, &r.1, 4) + r6::n_bitdiff(&first.2, &r.2, 4);
    }
    println!("R2R qkv_seg runs=21 n_bitdiff={worst}");
    assert_eq!(worst, 0, "seg launch not run-to-run bit-identical");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_qkv_seg_gate_rejects_and_launches_nothing() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let s = fixture_set(&gpu);
    let (oq, ok) = (out_buf(&gpu, 2048), out_buf(&gpu, 256));
    let good = [seg(&s.wq, oq.as_mut_ptr()), seg(&s.wk, ok.as_mut_ptr())];
    let mut bad_q = good;
    bad_q[0].rows = 1024; // Q must be 2048 rows
    let mut bad_kv = good;
    bad_kv[1].rows = 250; // % 16 != 0
    let mut null_out = good;
    null_out[1].out = std::ptr::null_mut();
    let x = s.x.as_ptr();
    let cases: Vec<(&str, i32)> = unsafe {
        vec![
            ("q_rows_1024", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(bad_q.as_ptr(), 2, x, 2048)),
            ("kv_rows_250", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(bad_kv.as_ptr(), 2, x, 2048)),
            ("null_out", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(null_out.as_ptr(), 2, x, 2048)),
            ("ncols_4096", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(good.as_ptr(), 2, x, 4096)),
            ("n_segs_0", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(good.as_ptr(), 0, x, 2048)),
            ("n_segs_5", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(good.as_ptr(), 5, x, 2048)),
            ("input_misaligned", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(good.as_ptr(), 2, x.add(1), 2048)),
            ("segs_null", dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(std::ptr::null(), 2, x, 2048)),
        ]
    };
    gpu.sync();
    let (bq, bk) = (read(&oq, 2048), read(&ok, 256));
    for (name, rc) in &cases {
        println!("REJECT {name} rc={rc}");
        assert_ne!(*rc, 0, "{name}: gate accepted");
    }
    assert!(r6::bytes_f32(&bq).iter().chain(r6::bytes_f32(&bk).iter()).all(|v| v.to_bits() == POISON.to_bits()), "a rejected call wrote output");
    println!("REJECT untouched=1 n_cases={}", cases.len());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_qkv_selection_fast_dispatch() {
    // FAST_DISPATCH is printed once per process: a child process runs the equality test and its stderr must carry the line with
    // body=v2 (a stale build without the entry fails to link; an old body prints body=v1 or no line).
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(&exe)
        .args(["r6_qkv_seg_equals_separate_both_layer_kinds", "--exact", "--nocapture", "--test-threads=1"])
        .output()
        .expect("spawn child test");
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    let txt = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "child failed:\n{txt}\n{err}");
    let l3 = err.lines().find(|l| l.starts_with("FAST_DISPATCH q4k_qkv_seg n_segs=3 "));
    let l2 = err.lines().find(|l| l.starts_with("FAST_DISPATCH q4k_qkv_seg n_segs=2 "));
    println!("SELECTION fast_dispatch={} line3={l3:?} line2={l2:?}", l3.is_some() && l2.is_some());
    for l in [l3, l2] {
        let l = l.expect("FAST_DISPATCH q4k_qkv_seg line missing (stale build?)");
        assert!(l.contains("q=2048x2048") && l.contains("kv=row8") && l.ends_with("body=v2"), "bad line {l}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_qkv_negative_control() {
    // The equality helper must catch a single flipped byte of a COMMITTED fixture copy (restored by a drop guard).
    let gpu = GpuDevice::init().expect("GPU init failed");
    assert!(!r6::capture_enabled(), "negative control must run without R6_CAPTURE");
    let name = "q4k_2048x2048.f32";
    let orig = r6::read_bytes(name).expect("fixture present");
    let copy = r6::fixture_dir().join(format!("{name}.qkvneg_{}", std::process::id()));
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _g = Guard(copy.clone());
    let mut mutated = orig.clone();
    mutated[4 * 1000] ^= 0x01;
    std::fs::write(&copy, &mutated).unwrap();
    let on_disk = std::fs::read(&copy).unwrap();
    let s = fixture_set(&gpu);
    let (gq, _, _) = run_seg(&gpu, &s, true);
    let n_ok = r6::n_bitdiff(&orig, &gq, 4);
    let n_mut = r6::n_bitdiff(&on_disk, &gq, 4);
    println!("NEG_CONTROL qkv_q n_bitdiff_orig={n_ok} n_bitdiff_mutated={n_mut}");
    assert_eq!(n_ok, 0);
    assert_eq!(n_mut, 1, "mutated fixture copy must differ from the kernel output in exactly one word");
    println!("NEG_CONTROL_FAILS=1");
}
