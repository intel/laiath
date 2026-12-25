// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe hc Q8_0 SOA -> BF16 widen kernel (`laiath_qwen4moe_hc_q8_widen_bf16`,
//! sycl/esimd_qwen4moe_hc_mix_decode.cpp, task item K1b) against the engine loader's widening.
//!
//! Host reference = weights_qwen4moe.rs `q8_0_rows_to_bf16` (copied below: `dequantize_q8_0` in f64, cast to f32,
//! then `f32_to_bf16_rne`), applied to the raw Q8_0 bytes; the kernel gets the SOA split of the same bytes
//! (weights.rs `split_q8_to_soa`, copied). Outputs must be equal byte for byte.
//! - `qwen4moe_hc_q8_widen_matches_loader_gguf`: real hc tensors of the GGUF named by `LAIATH_Q4M_GGUF` (first
//!   shard): `blk.0` and the last Q8_0 hc layer, `hc_attn` and `hc_ffn` (down [256, 8192] = rows [0, 256) of
//!   `*_down_inject`, inject [4, 8192] = rows [256, 260), up [8192, 256]) and the head (`output_hc_down` [256, 8192],
//!   `output_hc_up` [8192, 256]). Each output buffer carries a canary tail that must stay untouched. Control: the
//!   fraction of elements whose RNE result differs from truncation is printed and must be > 0 (rounding exercised).
//! - `qwen4moe_hc_q8_widen_edges_and_contract`: synthetic shapes that take the 256-element path only, the
//!   32-element tail path only and both (N % 256 != 0); scales covering +-0, subnormal, normal, 65504 and +-inf
//!   with q in [-128, 127]; NaN results (d = NaN, inf * 0) must be NaN (sign / payload are not compared: the host
//!   CPU and the GPU need not produce the same NaN bits); then the -4 contract (null, 16 B misalignment, shapes,
//!   overlap of out with d / q), each refused call leaving out unchanged (no launch).
//!
//! Needs a GPU (and the GGUF for the first test; fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_hc_q8_widen_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::laiath_qwen4moe_hc_q8_widen_bf16;
use laiath_model::gguf::GgufFile;

const Q8_BLK: usize = 34;
const DT_Q8_0: u32 = 8;
const HC: usize = 4;
const WIDE: usize = 8192;
const LOW_RANK: usize = 256;
const CANARY: u16 = 0xA5C3;
const PAD: usize = 64;

/// The tests of this file share the one process-wide GPU device: run them one at a time.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// weights_qwen4moe.rs `f32_to_bf16_rne` (verbatim logic).
fn f32_to_bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x40;
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// weights_qwen4moe.rs `q8_0_rows_to_bf16` (verbatim logic), as u16 values.
fn q8_0_rows_to_bf16(bytes: &[u8]) -> Vec<u16> {
    assert!(bytes.len() % Q8_BLK == 0);
    let mut out = Vec::with_capacity(bytes.len() / Q8_BLK * 32);
    let mut vals = [0f64; 32];
    for blk in bytes.chunks_exact(Q8_BLK) {
        laiath_model::reference::dequant::dequantize_q8_0(blk, &mut vals);
        for v in vals {
            out.push(f32_to_bf16_rne(v as f32));
        }
    }
    out
}

/// weights.rs `split_q8_to_soa`: AOS Q8_0 blocks -> (fp16 scales, int8 values).
fn split_q8_to_soa(packed: &[u8]) -> (Vec<u16>, Vec<i8>) {
    let mut scales = Vec::with_capacity(packed.len() / Q8_BLK);
    let mut values = Vec::with_capacity(packed.len() / Q8_BLK * 32);
    for blk in packed.chunks_exact(Q8_BLK) {
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        values.extend(blk[2..].iter().map(|&q| q as i8));
    }
    (scales, values)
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

fn read_raw(gguf: &GgufFile, name: &str, dims: &[u64]) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, DT_Q8_0, "{name}: dtype {} != Q8_0", t.dtype);
    assert_eq!(t.dims, dims, "{name}: dims {:?} != {dims:?}", t.dims);
    let nbytes = (dims[0] * dims[1]) as usize / 32 * Q8_BLK;
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

/// Widen `packed` (Q8_0 rows of `n_in`) on the device; returns (device out incl. canary tail, n elements).
fn widen_dev(gpu: &GpuDevice, packed: &[u8], rows: usize, n_in: usize) -> Vec<u16> {
    let n = rows * n_in;
    assert_eq!(packed.len(), n / 32 * Q8_BLK);
    let (d, q) = split_q8_to_soa(packed);
    let (dd, dq) = (upload(gpu, &d), upload(gpu, &q));
    let out = upload(gpu, &vec![CANARY; n + PAD]);
    let rc = unsafe { laiath_qwen4moe_hc_q8_widen_bf16(dd.as_ptr(), dq.as_ptr(), out.as_mut_ptr(), rows as i32, n_in as i32) };
    assert_eq!(rc, 0, "widen rows={rows} n_in={n_in} rc={rc}");
    gpu.sync();
    d2h(&out, n + PAD)
}

fn check_tail(h: &[u16], n: usize, what: &str) {
    assert!(h[n..].iter().all(|&v| v == CANARY), "{what}: write past out[{n}]");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_q8_widen_matches_loader_gguf() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let n_layers = gguf.get_u32(&format!("{arch}.block_count")).expect("block_count") as usize;
    let q8_hc = |l: usize| gguf.tensor_info(&format!("blk.{l}.hc_attn_down_inject.weight")).is_some_and(|t| t.dtype == DT_Q8_0);
    let last = (0..n_layers).rev().find(|&l| q8_hc(l)).expect("no Q8_0 hc layer");
    let rb = WIDE / 32 * Q8_BLK;

    // (name, packed bytes, rows, n_in)
    let mut cases: Vec<(String, Vec<u8>, usize, usize)> = Vec::new();
    for l in [0usize, last] {
        for g in ["hc_attn", "hc_ffn"] {
            let di = read_raw(&gguf, &format!("blk.{l}.{g}_down_inject.weight"), &[WIDE as u64, (LOW_RANK + HC) as u64]);
            let up = read_raw(&gguf, &format!("blk.{l}.{g}_up.weight"), &[LOW_RANK as u64, WIDE as u64]);
            cases.push((format!("blk.{l}.{g} down"), di[..LOW_RANK * rb].to_vec(), LOW_RANK, WIDE));
            cases.push((format!("blk.{l}.{g} inject"), di[LOW_RANK * rb..].to_vec(), HC, WIDE));
            cases.push((format!("blk.{l}.{g} up"), up, WIDE, LOW_RANK));
        }
    }
    cases.push(("output_hc_down".into(), read_raw(&gguf, "output_hc_down.weight", &[WIDE as u64, LOW_RANK as u64]), LOW_RANK, WIDE));
    cases.push(("output_hc_up".into(), read_raw(&gguf, "output_hc_up.weight", &[LOW_RANK as u64, WIDE as u64]), WIDE, LOW_RANK));

    let mut total = 0usize;
    for (name, packed, rows, n_in) in &cases {
        let n = rows * n_in;
        let want = q8_0_rows_to_bf16(packed);
        let got = widen_dev(&gpu, packed, *rows, *n_in);
        check_tail(&got, n, name);
        let n_diff = got[..n].iter().zip(&want).filter(|(a, b)| a != b).count();
        // control: elements where RNE differs from truncation (the rounding step is exercised)
        let (d, q) = split_q8_to_soa(packed);
        let n_rounded = (0..n)
            .filter(|&e| {
                let v = half::f16::from_bits(d[e / 32]).to_f32() * q[e] as f32;
                (v.to_bits() >> 16) as u16 != want[e]
            })
            .count();
        let n_nonzero = want.iter().filter(|&&v| v & 0x7FFF != 0).count();
        println!("{name:22} [{rows}, {n_in}] diff={n_diff} rounded={:.4} nonzero={:.4}", n_rounded as f64 / n as f64,
            n_nonzero as f64 / n as f64);
        assert_eq!(n_diff, 0, "{name}: {n_diff} elements differ from q8_0_rows_to_bf16");
        assert!(n_rounded > 0 && n_nonzero > n / 2, "{name}: comparison vacuous");
        total += n;
    }
    println!("HC-Q8-WIDEN: {} tensors, {total} elements byte-identical to q8_0_rows_to_bf16 (layers 0, {last}, head)",
        cases.len());
    println!("*** PASS (qwen4moe hc_q8_widen_bf16 == loader widening on the GGUF) ***");
}

/// Q8_0 AOS bytes from (fp16 scale bits per block, int8 values).
fn pack_q8(d: &[u16], q: &[i8]) -> Vec<u8> {
    assert_eq!(d.len() * 32, q.len());
    let mut b = Vec::with_capacity(d.len() * Q8_BLK);
    for (i, &s) in d.iter().enumerate() {
        b.extend_from_slice(&s.to_le_bytes());
        b.extend(q[i * 32..i * 32 + 32].iter().map(|&v| v as u8));
    }
    b
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_hc_q8_widen_edges_and_contract() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    // fp16 scale bit patterns: +0, -0, smallest / largest subnormal, smallest normal, 1, -1.5, 0.0123, 65504, -65504,
    // +inf, -inf, NaN, plus pseudo-random normals.
    let special: [u16; 13] = [0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBE00, 0x224C, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00];
    let mut seed = 0x1B_2026_1208u64;
    let mut next = move || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // (rows, n_in): main path only, tail only, both, and wider odd shapes
    for &(rows, n_in) in &[(2usize, 128usize), (1, 32), (3, 160), (5, 96), (7, 8192 + 32), (13, 256)] {
        let nb = rows * n_in / 32;
        let d: Vec<u16> = (0..nb)
            .map(|b| if b < special.len() { special[b] } else { half::f16::from_f32((next() >> 40) as f32 / (1u64 << 24) as f32 * 0.2 - 0.1).to_bits() })
            .collect();
        let mut q: Vec<i8> = (0..nb * 32).map(|_| (next() >> 56) as u8 as i8).collect();
        for b in 0..nb.min(special.len()) {
            q[b * 32] = -128;
            q[b * 32 + 1] = 127;
            q[b * 32 + 2] = 0; // inf * 0 -> NaN
        }
        let packed = pack_q8(&d, &q);
        let want = q8_0_rows_to_bf16(&packed);
        let n = rows * n_in;
        let got = widen_dev(&gpu, &packed, rows, n_in);
        check_tail(&got, n, &format!("[{rows}, {n_in}]"));
        let is_nan = |v: u16| (v & 0x7F80) == 0x7F80 && (v & 0x007F) != 0;
        let mut n_nan = 0usize;
        for e in 0..n {
            if is_nan(want[e]) {
                assert!(is_nan(got[e]), "[{rows}, {n_in}] e={e}: want NaN {:#06x}, got {:#06x}", want[e], got[e]);
                n_nan += 1;
            } else {
                assert_eq!(got[e], want[e], "[{rows}, {n_in}] e={e} d={:#06x} q={}", d[e / 32], q[e]);
            }
        }
        println!("[{rows:2}, {n_in:4}] n={n:6} main={} tail_blocks={} byte-identical (NaN-class {n_nan})", n / 256,
            (n % 256) / 32);
        if nb >= special.len() {
            assert!(n_nan > 0, "NaN cases not exercised");
        }
    }

    // -4 contract: no launch (out unchanged).
    let (rows, n_in) = (4usize, 256usize);
    let n = rows * n_in;
    let dd = upload(&gpu, &vec![0x3C00u16; n / 32 + 8]);
    let dq = upload(&gpu, &vec![1i8; n + 16]);
    let out = upload(&gpu, &vec![CANARY; n + PAD]);
    let big = upload(&gpu, &vec![0u8; 4 * n + 64]); // one allocation for the overlap cases
    let (d, q, o) = (dd.as_ptr(), dq.as_ptr(), out.as_mut_ptr());
    let call = |d: *const u16, q: *const i8, o: *mut u16, r: i32, k: i32| unsafe { laiath_qwen4moe_hc_q8_widen_bf16(d, q, o, r, k) };
    let (r, k) = (rows as i32, n_in as i32);
    let bp = big.as_mut_ptr();
    let cases: Vec<(&str, i32)> = vec![
        ("null d", call(std::ptr::null(), q, o, r, k)),
        ("null q", call(d, std::ptr::null(), o, r, k)),
        ("null out", call(d, q, std::ptr::null_mut(), r, k)),
        ("misaligned d (+2 B)", call(unsafe { d.add(1) }, q, o, r, k)),
        ("misaligned d (+8 B)", call(unsafe { d.add(4) }, q, o, r, k)),
        ("misaligned q (+1 B)", call(d, unsafe { q.add(1) }, o, r, k)),
        ("misaligned out (+2 B)", call(d, q, unsafe { o.add(1) }, r, k)),
        ("n_in % 32 != 0", call(d, q, o, r, 48)),
        ("n_in 0", call(d, q, o, r, 0)),
        ("n_in < 0", call(d, q, o, r, -32)),
        ("rows 0", call(d, q, o, 0, k)),
        ("rows < 0", call(d, q, o, -1, k)),
        // out [bp, bp + 2n) against q / d placed inside or at its edges
        ("out == q", call(d, bp as *const i8, bp as *mut u16, r, k)),
        ("q inside out", call(d, unsafe { bp.add(n) } as *const i8, bp as *mut u16, r, k)),
        ("q ends inside out", call(d, bp as *const i8, unsafe { bp.add(n - 16) } as *mut u16, r, k)),
        ("d inside out", call(unsafe { bp.add(2 * n - 16) } as *const u16, q, bp as *mut u16, r, k)),
        ("d ends inside out", call(bp as *const u16, q, unsafe { bp.add(n / 16 - 16) } as *mut u16, r, k)),
    ];
    gpu.sync();
    for (what, rc) in &cases {
        assert_eq!(*rc, -4, "{what}: rc={rc}");
    }
    assert!(d2h(&out, n + PAD).iter().all(|&v| v == CANARY), "a refused call wrote out");
    // Adjacent but disjoint ranges are accepted: out right after q's end, d right after out's end.
    assert_eq!(call(d, bp as *const i8, unsafe { bp.add(n) } as *mut u16, r, k), 0, "out adjacent to q");
    assert_eq!(call(unsafe { bp.add(3 * n) } as *const u16, q, unsafe { bp.add(n) } as *mut u16, r, k), 0, "d adjacent to out");
    // d and q may overlap each other (both only read).
    assert_eq!(call(bp as *const u16, bp as *const i8, o, r, k), 0, "d overlapping q");
    gpu.sync();
    println!("HC-Q8-WIDEN contract: {} refused calls -4 with out unchanged; adjacent / read-read overlap accepted", cases.len());
    println!("*** PASS (qwen4moe hc_q8_widen_bf16 edges + -4 contract) ***");
}
