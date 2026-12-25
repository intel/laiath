// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Scratch bound of the qwen4moe PREFILL routed MoE of a Q4_K layer (`laiath_qwen4moe_moe_kq_prefill`,
//! sycl/esimd_qwen4moe_moe_kq_prefill.cpp).
//!
//! The engine allocates the routed scratch with exactly `moe_kq_prefill_scratch_bytes(m)` bytes. When the scratch
//! size is a whole number of 64 KiB pages, any byte written past its end hits an unmapped page (GPU page fault,
//! UR_RESULT_ERROR_DEVICE_LOST). The rt v2 top-k rank pass once wrote all 512 slots of the last, partial 64-token
//! routing chunk, i.e. up to 63 * 8 * 4 B past the end (m = 727, 3121, 3919, ... have page-exact scratch sizes).
//!
//! Case: real weights of Q4_K layer 8 of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), laid out as the engine
//! holds them (Q4_K SOA gate/up, Q5_K SOA down, bf16 router). x = N(0,1) rows. For m = 65, 727, 3121, 3919 the call
//! gets scratch_bytes = moe_kq_prefill_scratch_bytes(m) exactly, inside a larger buffer whose next 4 KiB hold a
//! 0xA5 sentinel. Asserted: no sentinel byte changes, and the output is bit-identical to the first m rows of an
//! m = 4096 call (rows are independent of m).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_kq_prefill_scratch_bound_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_moe_kq_prefill, moe_kq_prefill_scratch_bytes, MOE_KQ_PREFILL_M_MAX, MOE_KQ_PREFILL_SHAPE,
};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const Q4_BLK: usize = 144;
const Q5_BLK: usize = 176;
const MMAX: usize = 4096;
const LAYER: usize = 8;
const GUARD: usize = 4096;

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

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_kq_prefill_stays_inside_exact_scratch() {
    assert_eq!(MOE_KQ_PREFILL_SHAPE, (HIDDEN, FFN, NEXP, K));
    assert_eq!(MOE_KQ_PREFILL_M_MAX, MMAX);
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");

    // Layer 8 in the engine's layout.
    let n = |s: &str| format!("blk.{LAYER}.{s}.weight");
    let q4b = NEXP * FFN * (HIDDEN / 256) * Q4_BLK;
    let q5b = NEXP * HIDDEN * (FFN / 256) * Q5_BLK;
    let q4f = [(0, 2), (2, 2), (4, 12), (16, 128)];
    let router_f32 = upload(&gpu, &f32s(&read_tensor(&gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4)));
    let router = gpu.alloc::<u16>(NEXP * HIDDEN).unwrap();
    let gate: Vec<DeviceBuffer<u8>> =
        planes(&read_tensor(&gguf, &n("ffn_gate_exps"), 12, q4b), Q4_BLK, &q4f).iter().map(|p| upload(&gpu, p)).collect();
    let up: Vec<DeviceBuffer<u8>> =
        planes(&read_tensor(&gguf, &n("ffn_up_exps"), 12, q4b), Q4_BLK, &q4f).iter().map(|p| upload(&gpu, p)).collect();
    let down: Vec<DeviceBuffer<u8>> = planes(&read_tensor(&gguf, &n("ffn_down_exps"), 13, q5b), Q5_BLK,
                                              &[(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)])
        .iter().map(|p| upload(&gpu, p)).collect();
    unsafe {
        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(router_f32.as_ptr(), router.as_mut_ptr(), (NEXP * HIDDEN) as i32), 0);
    }
    gpu.sync();

    let sb = moe_kq_prefill_scratch_bytes(MMAX);
    let d_scr = gpu.alloc::<u8>(sb + GUARD).unwrap();
    let d_out = gpu.alloc::<f32>(MMAX * HIDDEN).unwrap();
    let mut rng = Rng::new(0x9F_2027 + LAYER as u64);
    let x: Vec<f32> = (0..MMAX * HIDDEN).map(|_| rng.normal()).collect();
    let d_x = upload(&gpu, &x);
    let h = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    let run = |m: usize, scr_bytes: usize| -> Vec<f32> {
        let rc = unsafe {
            laiath_qwen4moe_moe_kq_prefill(
                d_x.as_ptr(), router.as_ptr(),
                h(&gate[0]), h(&gate[1]), gate[2].as_ptr(), gate[3].as_ptr(),
                h(&up[0]), h(&up[1]), up[2].as_ptr(), up[3].as_ptr(),
                h(&down[0]), h(&down[1]), down[2].as_ptr(), down[3].as_ptr(), down[4].as_ptr(),
                d_out.as_mut_ptr(), d_scr.as_mut_ptr(), scr_bytes as i64, m as i32,
                HIDDEN as i32, FFN as i32, NEXP as i32, K as i32)
        };
        assert_eq!(rc, 0, "m={m}: rc={rc}");
        gpu.sync();
        d2h(&d_out, m * HIDDEN)
    };

    let full = run(MMAX, sb);
    assert!(full.iter().all(|v| v.is_finite()), "m=4096: non-finite output");
    for &m in &[65usize, 727, 3121, 3919] {
        let end = moe_kq_prefill_scratch_bytes(m);
        let guard = vec![0xA5u8; GUARD];
        let gp = unsafe { d_scr.as_mut_ptr().add(end) };
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_h2d(gp, guard.as_ptr(), GUARD as i64) }, 0);
        let got = run(m, end);
        let mut back = vec![0u8; GUARD];
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(back.as_mut_ptr(), gp, GUARD as i64) }, 0);
        let dirty = back.iter().filter(|&&b| b != 0xA5).count();
        println!("MOE-KQ-PREFILL-SCRATCH m={m}: exact scratch {end} B (page-exact: {}), {dirty} of {GUARD} guard bytes written",
                 end % 65536 == 0);
        assert_eq!(dirty, 0, "m={m}: {dirty} bytes past the end of the exact scratch were written");
        assert_eq!(bits(&got), bits(&full[..m * HIDDEN]), "m={m}: exact-scratch rows differ from the m=4096 call");
    }
}
