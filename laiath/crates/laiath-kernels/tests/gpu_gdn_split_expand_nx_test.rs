// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-007 Phase 3 — GDN split/expand N× harness (§10.4 of
//! `2026-08-17-adr007-phase3-gdn-nx-expand-kernel-design`).
//!
//! No prior harness covered `*qkv_split_expand*` / `*gdn_gate*`. This file
//! exercises both the incumbent ratio-2 layout (n_qk=16, n_v=32) and the new
//! ratio-3 layout (n_qk=16, n_v=48, Qwen3.8-27B dense) across the seq/head-
//! expand family (T1/T2/T3) and the alpha-gate kernels (T4), per the seven
//! assertion classes in §10.4.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test gpu_gdn_split_expand_nx_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated
// unit tests for GDN split/expand (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`
// §P1 + `marker-vocabulary-spec.md` §6.6 Case-B convention; feature="M3-batching"
// matches the existing GDN family convention in gpu_gdn_test.rs / gpu_gdn_batch_n_m_test.rs).

use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as ewq;
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        lo + ((hi - lo) as f64 * u) as f32
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

const POISON_U16: u16 = 0xDEAD;

fn poison_f32(n: usize) -> Vec<f32> {
    vec![f32::NAN; n]
}
fn poison_u16(n: usize) -> Vec<u16> {
    vec![POISON_U16; n]
}

fn assert_no_poison_f32(buf: &[f32], name: &str) {
    for (i, &v) in buf.iter().enumerate() {
        assert!(!v.is_nan(), "{name}: poison (NaN) remains at index {i}");
    }
}
fn assert_no_poison_u16(buf: &[u16], name: &str) {
    for (i, &v) in buf.iter().enumerate() {
        assert_ne!(v, POISON_U16, "{name}: poison (0xDEAD) remains at index {i}");
    }
}

/// Assertion class 1: tiling self-consistency. For every token/dim, every
/// duplicated head r must carry the same value as head r=0 (bitwise).
fn assert_tiling_consistent_f32(buf: &[f32], seq: usize, n_qk: usize, n_v: usize, s_k: usize, name: &str) {
    let rep = n_v / n_qk;
    for t in 0..seq {
        for h in 0..n_qk {
            for r in 0..rep {
                for d in 0..s_k {
                    let a = buf[t * n_v * s_k + h * s_k + d];
                    let b = buf[t * n_v * s_k + (r * n_qk + h) * s_k + d];
                    assert_eq!(a.to_bits(), b.to_bits(),
                        "{name}: tiling mismatch t={t} h={h} r={r} d={d}");
                }
            }
        }
    }
}

fn assert_tiling_consistent_u16(buf: &[u16], seq: usize, n_qk: usize, n_v: usize, s_k: usize, name: &str) {
    let rep = n_v / n_qk;
    for t in 0..seq {
        for h in 0..n_qk {
            for r in 0..rep {
                for d in 0..s_k {
                    let a = buf[t * n_v * s_k + h * s_k + d];
                    let b = buf[t * n_v * s_k + (r * n_qk + h) * s_k + d];
                    assert_eq!(a, b, "{name}: tiling mismatch t={t} h={h} r={r} d={d}");
                }
            }
        }
    }
}

/// CPU reference for the `_seq` family (channels-first src -> seq-major dst).
fn cpu_ref_seq_f32(src: &[f32], seq: usize, n_qk: usize, n_v: usize, s_k: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q_exp = vec![0.0f32; seq * n_v * s_k];
    let mut k_exp = vec![0.0f32; seq * n_v * s_k];
    let mut v_out = vec![0.0f32; seq * n_v * s_k];
    for t in 0..seq {
        for h in 0..n_v {
            let src_qk = h % n_qk;
            for d in 0..s_k {
                let idx = t * n_v * s_k + h * s_k + d;
                let q_ch = src_qk * s_k + d;
                let k_ch = n_qk * s_k + src_qk * s_k + d;
                let v_ch = 2 * n_qk * s_k + h * s_k + d;
                q_exp[idx] = src[q_ch * seq + t];
                k_exp[idx] = src[k_ch * seq + t];
                v_out[idx] = src[v_ch * seq + t];
            }
        }
    }
    (q_exp, k_exp, v_out)
}

fn cpu_ref_seq_u16(src: &[u16], seq: usize, n_qk: usize, n_v: usize, s_k: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut q_exp = vec![0u16; seq * n_v * s_k];
    let mut k_exp = vec![0u16; seq * n_v * s_k];
    let mut v_out = vec![0u16; seq * n_v * s_k];
    for t in 0..seq {
        for h in 0..n_v {
            let src_qk = h % n_qk;
            for d in 0..s_k {
                let idx = t * n_v * s_k + h * s_k + d;
                let q_ch = src_qk * s_k + d;
                let k_ch = n_qk * s_k + src_qk * s_k + d;
                let v_ch = 2 * n_qk * s_k + h * s_k + d;
                q_exp[idx] = src[q_ch * seq + t];
                k_exp[idx] = src[k_ch * seq + t];
                v_out[idx] = src[v_ch * seq + t];
            }
        }
    }
    (q_exp, k_exp, v_out)
}

/// CPU reference for the token-major single-token entry points (A3/A9):
/// qkv[qkv_dim] -> q_exp/k_exp/v[n_v*s_k].
fn cpu_ref_token_f32(qkv: &[f32], n_qk: usize, n_v: usize, s_k: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = n_qk * s_k;
    let rep = n_v / n_qk;
    let mut q_exp = vec![0.0f32; n_v * s_k];
    let mut k_exp = vec![0.0f32; n_v * s_k];
    let mut v = vec![0.0f32; n_v * s_k];
    for head in 0..n_qk {
        for d in 0..s_k {
            let q_val = qkv[head * s_k + d];
            let k_val = qkv[q_dim + head * s_k + d];
            for r in 0..rep {
                q_exp[(r * n_qk + head) * s_k + d] = q_val;
                k_exp[(r * n_qk + head) * s_k + d] = k_val;
            }
        }
    }
    for j in 0..(n_v * s_k) {
        v[j] = qkv[2 * q_dim + j];
    }
    (q_exp, k_exp, v)
}

fn cpu_ref_token_u16(qkv: &[u16], n_qk: usize, n_v: usize, s_k: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let q_dim = n_qk * s_k;
    let rep = n_v / n_qk;
    let mut q_exp = vec![0u16; n_v * s_k];
    let mut k_exp = vec![0u16; n_v * s_k];
    let mut v = vec![0u16; n_v * s_k];
    for head in 0..n_qk {
        for d in 0..s_k {
            let q_val = qkv[head * s_k + d];
            let k_val = qkv[q_dim + head * s_k + d];
            for r in 0..rep {
                q_exp[(r * n_qk + head) * s_k + d] = q_val;
                k_exp[(r * n_qk + head) * s_k + d] = k_val;
            }
        }
    }
    for j in 0..(n_v * s_k) {
        v[j] = qkv[2 * q_dim + j];
    }
    (q_exp, k_exp, v)
}

// rep=4 is not a shipping model geometry; it is the smallest ratio at which a
// single launch has both `dst_col_base > 0` and `dup_col_offset >= 0`, which is
// the only pairing that distinguishes the absolute `dup_col_offset` ABI
// (esimd_elementwise.cpp:1139, bf16_gdn_kernels.cpp:3311) from a relative one --
// under relative semantics the last duplicate writes column 5*q_dim and goes OOB.
const GEOMETRIES: [(usize, usize, usize); 3] = [(16, 32, 128), (16, 48, 128), (16, 64, 128)];
const SEQS: [usize; 7] = [1, 24, 63, 64, 65, 117, 413];

fn make_seq_src_f32(seed: u64, qkv_dim: usize, seq: usize) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..qkv_dim * seq).map(|_| rng.next_f32_uniform(-4.0, 4.0)).collect()
}
fn make_seq_src_u16(seed: u64, qkv_dim: usize, seq: usize) -> Vec<u16> {
    let mut rng = Lcg(seed);
    (0..qkv_dim * seq)
        .map(|_| {
            let v = (rng.next_u32() & 0xFFFF) as u16;
            if v == POISON_U16 { v ^ 1 } else { v }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Assertion classes 1+2: tiling self-consistency + poison-fill full coverage,
// for the `_seq` family: B1 (naive f32), B2 (esimd v1 f32), C1 (esimd v2 f32),
// B3 (esimd v1 bf16), C2 (esimd v2 bf16).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_seq_family_tiling_and_full_coverage() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let qkv_dim = 2 * n_qk * s_k + n_v * s_k;
        for &seq in SEQS.iter() {
            let dst_size = seq * n_v * s_k;

            // f32 src, shared across the three f32 variants.
            let src_f32 = make_seq_src_f32(0x1234_5678 ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let d_src = gpu.alloc::<f32>(qkv_dim * seq).expect("alloc src");
            d_src.copy_from_host(&src_f32).expect("h2d src");

            for (name, f) in [
                ("laiath_qkv_split_expand_seq", ew::laiath_qkv_split_expand_seq as unsafe fn(*const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32),
                ("laiath_esimd_qkv_split_expand_seq", ew::laiath_esimd_qkv_split_expand_seq),
                ("laiath_esimd_qkv_split_expand_seq_v2", ew::laiath_esimd_qkv_split_expand_seq_v2),
            ] {
                let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q");
                let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k");
                let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v");
                d_q.copy_from_host(&poison_f32(dst_size)).expect("h2d poison q");
                d_k.copy_from_host(&poison_f32(dst_size)).expect("h2d poison k");
                d_v.copy_from_host(&poison_f32(dst_size)).expect("h2d poison v");

                let rc = unsafe {
                    f(d_src.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc} at n_qk={n_qk} n_v={n_v} seq={seq}");
                gpu.sync();

                let mut q = vec![0.0f32; dst_size];
                let mut k = vec![0.0f32; dst_size];
                let mut v = vec![0.0f32; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");

                assert_no_poison_f32(&q, &format!("{name} q_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_no_poison_f32(&k, &format!("{name} k_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_no_poison_f32(&v, &format!("{name} v_out n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_tiling_consistent_f32(&q, seq, n_qk, n_v, s_k, &format!("{name} q_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_tiling_consistent_f32(&k, seq, n_qk, n_v, s_k, &format!("{name} k_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
            }

            // bf16 src, shared across the two bf16 variants.
            let src_u16 = make_seq_src_u16(0x9ABC_DEF0 ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let d_src_bf = gpu.alloc::<u16>(qkv_dim * seq).expect("alloc src bf16");
            d_src_bf.copy_from_host(&src_u16).expect("h2d src bf16");

            for (name, f) in [
                ("laiath_esimd_qkv_split_expand_seq_bf16_v1", ew::laiath_esimd_qkv_split_expand_seq_bf16_v1 as unsafe fn(*const u16, *mut u16, *mut u16, *mut u16, i32, i32, i32, i32) -> i32),
                ("laiath_esimd_qkv_split_expand_seq_bf16", ew::laiath_esimd_qkv_split_expand_seq_bf16),
            ] {
                let d_q = gpu.alloc::<u16>(dst_size).expect("alloc q bf16");
                let d_k = gpu.alloc::<u16>(dst_size).expect("alloc k bf16");
                let d_v = gpu.alloc::<u16>(dst_size).expect("alloc v bf16");
                d_q.copy_from_host(&poison_u16(dst_size)).expect("h2d poison q");
                d_k.copy_from_host(&poison_u16(dst_size)).expect("h2d poison k");
                d_v.copy_from_host(&poison_u16(dst_size)).expect("h2d poison v");

                let rc = unsafe {
                    f(d_src_bf.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc} at n_qk={n_qk} n_v={n_v} seq={seq}");
                gpu.sync();

                let mut q = vec![0u16; dst_size];
                let mut k = vec![0u16; dst_size];
                let mut v = vec![0u16; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");

                assert_no_poison_u16(&q, &format!("{name} q_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_no_poison_u16(&k, &format!("{name} k_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_no_poison_u16(&v, &format!("{name} v_out n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_tiling_consistent_u16(&q, seq, n_qk, n_v, s_k, &format!("{name} q_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
                assert_tiling_consistent_u16(&k, seq, n_qk, n_v, s_k, &format!("{name} k_exp n_qk={n_qk} n_v={n_v} seq={seq}"));
            }
        }
    }
    println!("*** PASS: tiling self-consistency + full coverage, all ratios, all seq ***");
}

// ---------------------------------------------------------------------------
// Assertion class 3: CPU-reference bitwise comparison, `_seq` family.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_seq_family_cpu_reference_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let qkv_dim = 2 * n_qk * s_k + n_v * s_k;
        for &seq in SEQS.iter() {
            let dst_size = seq * n_v * s_k;

            let src_f32 = make_seq_src_f32(0x5555_AAAA ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let (rq, rk, rv) = cpu_ref_seq_f32(&src_f32, seq, n_qk, n_v, s_k);
            let d_src = gpu.alloc::<f32>(qkv_dim * seq).expect("alloc src");
            d_src.copy_from_host(&src_f32).expect("h2d src");

            for (name, f) in [
                ("laiath_qkv_split_expand_seq", ew::laiath_qkv_split_expand_seq as unsafe fn(*const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32),
                ("laiath_esimd_qkv_split_expand_seq", ew::laiath_esimd_qkv_split_expand_seq),
                ("laiath_esimd_qkv_split_expand_seq_v2", ew::laiath_esimd_qkv_split_expand_seq_v2),
            ] {
                let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q");
                let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k");
                let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v");
                let rc = unsafe {
                    f(d_src.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc}");
                gpu.sync();

                let mut q = vec![0.0f32; dst_size];
                let mut k = vec![0.0f32; dst_size];
                let mut v = vec![0.0f32; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");

                for i in 0..dst_size {
                    assert_eq!(q[i].to_bits(), rq[i].to_bits(), "{name}: q_exp mismatch at {i} (n_qk={n_qk} n_v={n_v} seq={seq})");
                    assert_eq!(k[i].to_bits(), rk[i].to_bits(), "{name}: k_exp mismatch at {i} (n_qk={n_qk} n_v={n_v} seq={seq})");
                    assert_eq!(v[i].to_bits(), rv[i].to_bits(), "{name}: v_out mismatch at {i} (n_qk={n_qk} n_v={n_v} seq={seq})");
                }
            }

            let src_u16 = make_seq_src_u16(0xBEEF_0001 ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let (rq16, rk16, rv16) = cpu_ref_seq_u16(&src_u16, seq, n_qk, n_v, s_k);
            let d_src_bf = gpu.alloc::<u16>(qkv_dim * seq).expect("alloc src bf16");
            d_src_bf.copy_from_host(&src_u16).expect("h2d src bf16");

            for (name, f) in [
                ("laiath_esimd_qkv_split_expand_seq_bf16_v1", ew::laiath_esimd_qkv_split_expand_seq_bf16_v1 as unsafe fn(*const u16, *mut u16, *mut u16, *mut u16, i32, i32, i32, i32) -> i32),
                ("laiath_esimd_qkv_split_expand_seq_bf16", ew::laiath_esimd_qkv_split_expand_seq_bf16),
            ] {
                let d_q = gpu.alloc::<u16>(dst_size).expect("alloc q bf16");
                let d_k = gpu.alloc::<u16>(dst_size).expect("alloc k bf16");
                let d_v = gpu.alloc::<u16>(dst_size).expect("alloc v bf16");
                let rc = unsafe {
                    f(d_src_bf.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc}");
                gpu.sync();

                let mut q = vec![0u16; dst_size];
                let mut k = vec![0u16; dst_size];
                let mut v = vec![0u16; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");

                assert_eq!(q, rq16, "{name}: q_exp mismatch (n_qk={n_qk} n_v={n_v} seq={seq})");
                assert_eq!(k, rk16, "{name}: k_exp mismatch (n_qk={n_qk} n_v={n_v} seq={seq})");
                assert_eq!(v, rv16, "{name}: v_out mismatch (n_qk={n_qk} n_v={n_v} seq={seq})");
            }
        }
    }
    println!("*** PASS: CPU-reference bitwise equality, all ratios, all seq ***");
}

// ---------------------------------------------------------------------------
// Assertion class 3 (token-major): A3/A9 pure-copy split+expand kernels.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_token_major_split_expand_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let q_dim = n_qk * s_k;
        let qkv_dim = 2 * q_dim + n_v * s_k;
        let dst_size = n_v * s_k;

        // A9: f32 laiath_qkv_split_expand.
        let mut rng = Lcg(0x1111_2222 ^ (n_v as u64));
        let qkv_f32: Vec<f32> = (0..qkv_dim).map(|_| rng.next_f32_uniform(-3.0, 3.0)).collect();
        let (rq, rk, rv) = cpu_ref_token_f32(&qkv_f32, n_qk, n_v, s_k);

        let d_qkv = gpu.alloc::<f32>(qkv_dim).expect("alloc qkv");
        d_qkv.copy_from_host(&qkv_f32).expect("h2d qkv");
        let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q");
        let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k");
        let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v");
        d_q.copy_from_host(&poison_f32(dst_size)).expect("h2d poison q");
        d_k.copy_from_host(&poison_f32(dst_size)).expect("h2d poison k");
        d_v.copy_from_host(&poison_f32(dst_size)).expect("h2d poison v");

        let rc = unsafe {
            ewq::laiath_qkv_split_expand(d_qkv.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                n_qk as i32, n_v as i32, s_k as i32)
        };
        assert_eq!(rc, 0, "laiath_qkv_split_expand rc={rc}");
        gpu.sync();

        let mut q = vec![0.0f32; dst_size];
        let mut k = vec![0.0f32; dst_size];
        let mut v = vec![0.0f32; dst_size];
        d_q.copy_to_host(&mut q).expect("d2h q");
        d_k.copy_to_host(&mut k).expect("d2h k");
        d_v.copy_to_host(&mut v).expect("d2h v");

        assert_no_poison_f32(&q, "laiath_qkv_split_expand q_exp");
        assert_no_poison_f32(&k, "laiath_qkv_split_expand k_exp");
        assert_no_poison_f32(&v, "laiath_qkv_split_expand v");
        assert_tiling_consistent_f32(&q, 1, n_qk, n_v, s_k, "laiath_qkv_split_expand q_exp");
        assert_tiling_consistent_f32(&k, 1, n_qk, n_v, s_k, "laiath_qkv_split_expand k_exp");
        for i in 0..dst_size {
            assert_eq!(q[i].to_bits(), rq[i].to_bits(), "laiath_qkv_split_expand: q_exp mismatch at {i}");
            assert_eq!(k[i].to_bits(), rk[i].to_bits(), "laiath_qkv_split_expand: k_exp mismatch at {i}");
            assert_eq!(v[i].to_bits(), rv[i].to_bits(), "laiath_qkv_split_expand: v mismatch at {i}");
        }

        // A3: bf16 laiath_qkv_split_expand_bf16.
        let mut rng16 = Lcg(0x3333_4444 ^ (n_v as u64));
        // Exclude POISON_U16 from the source, as make_seq_src_u16 does: a source
        // value that happens to equal the sentinel is copied faithfully by the
        // kernel and would false-fire assert_no_poison_u16 below.
        let qkv_u16: Vec<u16> = (0..qkv_dim)
            .map(|_| {
                let v = (rng16.next_u32() & 0xFFFF) as u16;
                if v == POISON_U16 { v ^ 1 } else { v }
            })
            .collect();
        let (rq16, rk16, rv16) = cpu_ref_token_u16(&qkv_u16, n_qk, n_v, s_k);

        let d_qkv16 = gpu.alloc::<u16>(qkv_dim).expect("alloc qkv bf16");
        d_qkv16.copy_from_host(&qkv_u16).expect("h2d qkv bf16");
        let d_q16 = gpu.alloc::<u16>(dst_size).expect("alloc q bf16");
        let d_k16 = gpu.alloc::<u16>(dst_size).expect("alloc k bf16");
        let d_v16 = gpu.alloc::<u16>(dst_size).expect("alloc v bf16");
        d_q16.copy_from_host(&poison_u16(dst_size)).expect("h2d poison q");
        d_k16.copy_from_host(&poison_u16(dst_size)).expect("h2d poison k");
        d_v16.copy_from_host(&poison_u16(dst_size)).expect("h2d poison v");

        let rc = unsafe {
            ewq::laiath_qkv_split_expand_bf16(d_qkv16.as_ptr(), d_q16.as_mut_ptr(), d_k16.as_mut_ptr(), d_v16.as_mut_ptr(),
                n_qk as i32, n_v as i32, s_k as i32)
        };
        assert_eq!(rc, 0, "laiath_qkv_split_expand_bf16 rc={rc}");
        gpu.sync();

        let mut q16 = vec![0u16; dst_size];
        let mut k16 = vec![0u16; dst_size];
        let mut v16 = vec![0u16; dst_size];
        d_q16.copy_to_host(&mut q16).expect("d2h q");
        d_k16.copy_to_host(&mut k16).expect("d2h k");
        d_v16.copy_to_host(&mut v16).expect("d2h v");

        assert_no_poison_u16(&q16, "laiath_qkv_split_expand_bf16 q_exp");
        assert_no_poison_u16(&k16, "laiath_qkv_split_expand_bf16 k_exp");
        assert_no_poison_u16(&v16, "laiath_qkv_split_expand_bf16 v");
        assert_tiling_consistent_u16(&q16, 1, n_qk, n_v, s_k, "laiath_qkv_split_expand_bf16 q_exp");
        assert_tiling_consistent_u16(&k16, 1, n_qk, n_v, s_k, "laiath_qkv_split_expand_bf16 k_exp");
        assert_eq!(q16, rq16, "laiath_qkv_split_expand_bf16: q_exp mismatch");
        assert_eq!(k16, rk16, "laiath_qkv_split_expand_bf16: k_exp mismatch");
        assert_eq!(v16, rv16, "laiath_qkv_split_expand_bf16: v mismatch");
    }
    println!("*** PASS: token-major (A3/A9) tiling + coverage + CPU reference, all ratios ***");
}

// ---------------------------------------------------------------------------
// Assertion class 5: v1<->v2 (and naive) bitwise agreement for T3 (C1/C2),
// at all ratios.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_v1_v2_naive_agreement() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let qkv_dim = 2 * n_qk * s_k + n_v * s_k;
        for &seq in [1usize, 65, 413].iter() {
            let dst_size = seq * n_v * s_k;

            // f32: naive (B1) vs esimd v1 (B2) vs esimd v2 (C1).
            let src_f32 = make_seq_src_f32(0x7777_1234 ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let d_src = gpu.alloc::<f32>(qkv_dim * seq).expect("alloc src");
            d_src.copy_from_host(&src_f32).expect("h2d src");

            let mut outputs_f32: Vec<(&str, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
            for (name, f) in [
                ("naive", ew::laiath_qkv_split_expand_seq as unsafe fn(*const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32),
                ("v1", ew::laiath_esimd_qkv_split_expand_seq),
                ("v2", ew::laiath_esimd_qkv_split_expand_seq_v2),
            ] {
                let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q");
                let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k");
                let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v");
                let rc = unsafe {
                    f(d_src.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc}");
                gpu.sync();
                let mut q = vec![0.0f32; dst_size];
                let mut k = vec![0.0f32; dst_size];
                let mut v = vec![0.0f32; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");
                outputs_f32.push((name, q, k, v));
            }
            let (_, ref q0, ref k0, ref v0) = outputs_f32[0];
            for (name, q, k, v) in outputs_f32.iter().skip(1) {
                assert_eq!(q, q0, "f32 {name} q_exp differs from naive at n_qk={n_qk} n_v={n_v} seq={seq}");
                assert_eq!(k, k0, "f32 {name} k_exp differs from naive at n_qk={n_qk} n_v={n_v} seq={seq}");
                assert_eq!(v, v0, "f32 {name} v_out differs from naive at n_qk={n_qk} n_v={n_v} seq={seq}");
            }

            // bf16: v1 (B3) vs v2 (C2).
            let src_u16 = make_seq_src_u16(0x8888_4321 ^ (seq as u64) ^ ((n_v as u64) << 8), qkv_dim, seq);
            let d_src_bf = gpu.alloc::<u16>(qkv_dim * seq).expect("alloc src bf16");
            d_src_bf.copy_from_host(&src_u16).expect("h2d src bf16");

            let mut outputs_u16: Vec<(&str, Vec<u16>, Vec<u16>, Vec<u16>)> = Vec::new();
            for (name, f) in [
                ("v1", ew::laiath_esimd_qkv_split_expand_seq_bf16_v1 as unsafe fn(*const u16, *mut u16, *mut u16, *mut u16, i32, i32, i32, i32) -> i32),
                ("v2", ew::laiath_esimd_qkv_split_expand_seq_bf16),
            ] {
                let d_q = gpu.alloc::<u16>(dst_size).expect("alloc q bf16");
                let d_k = gpu.alloc::<u16>(dst_size).expect("alloc k bf16");
                let d_v = gpu.alloc::<u16>(dst_size).expect("alloc v bf16");
                let rc = unsafe {
                    f(d_src_bf.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                      seq as i32, n_qk as i32, n_v as i32, s_k as i32)
                };
                assert_eq!(rc, 0, "{name} rc={rc}");
                gpu.sync();
                let mut q = vec![0u16; dst_size];
                let mut k = vec![0u16; dst_size];
                let mut v = vec![0u16; dst_size];
                d_q.copy_to_host(&mut q).expect("d2h q");
                d_k.copy_to_host(&mut k).expect("d2h k");
                d_v.copy_to_host(&mut v).expect("d2h v");
                outputs_u16.push((name, q, k, v));
            }
            assert_eq!(outputs_u16[0].1, outputs_u16[1].1, "bf16 v1 vs v2 q_exp differ at n_qk={n_qk} n_v={n_v} seq={seq}");
            assert_eq!(outputs_u16[0].2, outputs_u16[1].2, "bf16 v1 vs v2 k_exp differ at n_qk={n_qk} n_v={n_v} seq={seq}");
            assert_eq!(outputs_u16[0].3, outputs_u16[1].3, "bf16 v1 vs v2 v_out differ at n_qk={n_qk} n_v={n_v} seq={seq}");
        }
    }
    println!("*** PASS: v1<->v2<->naive bitwise agreement, all ratios ***");
}

// ---------------------------------------------------------------------------
// Assertion class 6: divisibility guard fires rc==-4, destination untouched.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_divisibility_guard_fires() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let n_qk = 16i32;
    let n_v = 33i32; // not a multiple of 16
    let s_k = 128i32;
    let seq = 8i32;
    let dst_size = (seq * n_v * s_k) as usize;

    let src = make_seq_src_f32(0xABCD_EF01, (2 * n_qk * s_k + n_v * s_k) as usize, seq as usize);
    let d_src = gpu.alloc::<f32>(src.len()).expect("alloc src");
    d_src.copy_from_host(&src).expect("h2d src");

    let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q");
    let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k");
    let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v");
    d_q.copy_from_host(&poison_f32(dst_size)).expect("h2d poison q");
    d_k.copy_from_host(&poison_f32(dst_size)).expect("h2d poison k");
    d_v.copy_from_host(&poison_f32(dst_size)).expect("h2d poison v");

    let rc = unsafe {
        ew::laiath_qkv_split_expand_seq(d_src.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(), seq, n_qk, n_v, s_k)
    };
    assert_eq!(rc, -4, "expected -4 divisibility-guard rc, got {rc}");
    gpu.sync();

    let mut q = vec![0.0f32; dst_size];
    d_q.copy_to_host(&mut q).expect("d2h q");
    assert!(q.iter().all(|v| v.is_nan()), "destination was written despite rc==-4");
    println!("*** PASS: divisibility guard fires with rc==-4, destination untouched ***");
}

// ---------------------------------------------------------------------------
// Assertion class 4: fused conv1d+silu+split+expand (A2) vs conv1d_decode_silu
// (bf16) + qkv_split_expand_bf16 (A3), bitwise equal, all ratios.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_fused_conv1d_split_vs_two_launch_bf16() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let q_dim = n_qk * s_k;
        let qkv_dim = 2 * q_dim + n_v * s_k;
        let dst_size = n_v * s_k;

        let mut rng = Lcg(0xF00D_BEEF ^ (n_v as u64));
        let state: Vec<u16> = (0..qkv_dim * 3).map(|_| f32_to_bf16(rng.next_f32_uniform(-2.0, 2.0))).collect();
        let input: Vec<u16> = (0..qkv_dim).map(|_| f32_to_bf16(rng.next_f32_uniform(-2.0, 2.0))).collect();
        let weight: Vec<f32> = (0..qkv_dim * 4).map(|_| rng.next_f32_uniform(-1.0, 1.0)).collect();

        let d_state = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc state");
        let d_input = gpu.alloc::<u16>(qkv_dim).expect("alloc input");
        let d_weight = gpu.alloc::<f32>(qkv_dim * 4).expect("alloc weight");
        d_state.copy_from_host(&state).expect("h2d state");
        d_input.copy_from_host(&input).expect("h2d input");
        d_weight.copy_from_host(&weight).expect("h2d weight");

        // Fused (A2).
        let d_new_state_a = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state a");
        let d_q_a = gpu.alloc::<u16>(dst_size).expect("alloc q a");
        let d_k_a = gpu.alloc::<u16>(dst_size).expect("alloc k a");
        let d_v_a = gpu.alloc::<u16>(dst_size).expect("alloc v a");
        let rc = unsafe {
            ewq::laiath_conv1d_decode_silu_split_expand_bf16(
                d_state.as_ptr(), d_input.as_ptr(), d_weight.as_ptr(),
                d_new_state_a.as_mut_ptr(), d_q_a.as_mut_ptr(), d_k_a.as_mut_ptr(), d_v_a.as_mut_ptr(),
                n_qk as i32, n_v as i32, s_k as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_conv1d_decode_silu_split_expand_bf16 rc={rc}");
        gpu.sync();

        // Two-launch: conv1d_decode_silu_bf16 (over qkv_dim) + qkv_split_expand_bf16.
        let d_conv_out = gpu.alloc::<u16>(qkv_dim).expect("alloc conv_out");
        let d_new_state_b = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state b");
        let rc = unsafe {
            ewq::laiath_conv1d_decode_silu_bf16(
                d_state.as_ptr(), d_input.as_ptr(), d_weight.as_ptr(),
                d_conv_out.as_mut_ptr(), d_new_state_b.as_mut_ptr(), qkv_dim as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_conv1d_decode_silu_bf16 rc={rc}");
        gpu.sync();

        let d_q_b = gpu.alloc::<u16>(dst_size).expect("alloc q b");
        let d_k_b = gpu.alloc::<u16>(dst_size).expect("alloc k b");
        let d_v_b = gpu.alloc::<u16>(dst_size).expect("alloc v b");
        let rc = unsafe {
            ewq::laiath_qkv_split_expand_bf16(
                d_conv_out.as_ptr(), d_q_b.as_mut_ptr(), d_k_b.as_mut_ptr(), d_v_b.as_mut_ptr(),
                n_qk as i32, n_v as i32, s_k as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_qkv_split_expand_bf16 rc={rc}");
        gpu.sync();

        let mut new_state_a = vec![0u16; qkv_dim * 3];
        let mut new_state_b = vec![0u16; qkv_dim * 3];
        d_new_state_a.copy_to_host(&mut new_state_a).expect("d2h ns a");
        d_new_state_b.copy_to_host(&mut new_state_b).expect("d2h ns b");
        assert_eq!(new_state_a, new_state_b, "new_state mismatch at n_qk={n_qk} n_v={n_v}");

        let mut q_a = vec![0u16; dst_size]; let mut q_b = vec![0u16; dst_size];
        let mut k_a = vec![0u16; dst_size]; let mut k_b = vec![0u16; dst_size];
        let mut v_a = vec![0u16; dst_size]; let mut v_b = vec![0u16; dst_size];
        d_q_a.copy_to_host(&mut q_a).expect("d2h q_a"); d_q_b.copy_to_host(&mut q_b).expect("d2h q_b");
        d_k_a.copy_to_host(&mut k_a).expect("d2h k_a"); d_k_b.copy_to_host(&mut k_b).expect("d2h k_b");
        d_v_a.copy_to_host(&mut v_a).expect("d2h v_a"); d_v_b.copy_to_host(&mut v_b).expect("d2h v_b");

        assert_eq!(q_a, q_b, "fused vs 2-launch q_exp mismatch at n_qk={n_qk} n_v={n_v}");
        assert_eq!(k_a, k_b, "fused vs 2-launch k_exp mismatch at n_qk={n_qk} n_v={n_v}");
        assert_eq!(v_a, v_b, "fused vs 2-launch v mismatch at n_qk={n_qk} n_v={n_v}");
    }
    println!("*** PASS: fused conv1d+split (A2) bitwise equals 2-launch (conv1d_decode_silu_bf16 + A3), all ratios ***");
}

// ---------------------------------------------------------------------------
// Assertion class 7: T4 gate kernels with DISTINCT per-head weights, so a
// wrong h_idx mapping is actually detectable.
// ---------------------------------------------------------------------------
fn softplus_ref(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gdn_gate_distinct_per_head_weights() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &n_heads in [32usize, 48usize].iter() {
        for &seq in [1usize, 7usize].iter() {
            let total = seq * n_heads;
            let mut rng = Lcg(0xCAFE_1234 ^ (n_heads as u64) ^ ((seq as u64) << 16));

            // Distinct per-head ssm_a / dt_bias -- constant weights would not
            // detect a wrong h_idx mapping.
            let ssm_a: Vec<f32> = (0..n_heads).map(|h| 0.1 + h as f32 * 0.037).collect();
            let dt_bias: Vec<f32> = (0..n_heads).map(|h| -0.5 + h as f32 * 0.021).collect();
            let alpha_f32: Vec<f32> = (0..total).map(|_| rng.next_f32_uniform(-3.0, 3.0)).collect();

            let ref_gate: Vec<f32> = (0..total)
                .map(|i| {
                    let h = i % n_heads;
                    ssm_a[h] * softplus_ref(alpha_f32[i] + dt_bias[h])
                })
                .collect();

            // f32 laiath_gdn_gate.
            let d_alpha = gpu.alloc::<f32>(total).expect("alloc alpha");
            let d_ssm_a = gpu.alloc::<f32>(n_heads).expect("alloc ssm_a");
            let d_dt_bias = gpu.alloc::<f32>(n_heads).expect("alloc dt_bias");
            let d_gate = gpu.alloc::<f32>(total).expect("alloc gate");
            d_alpha.copy_from_host(&alpha_f32).expect("h2d alpha");
            d_ssm_a.copy_from_host(&ssm_a).expect("h2d ssm_a");
            d_dt_bias.copy_from_host(&dt_bias).expect("h2d dt_bias");

            let rc = unsafe {
                ewq::laiath_gdn_gate(d_alpha.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(), d_gate.as_mut_ptr(), total as i32, n_heads as i32)
            };
            assert_eq!(rc, 0, "laiath_gdn_gate rc={rc}");
            gpu.sync();
            let mut gate = vec![0.0f32; total];
            d_gate.copy_to_host(&mut gate).expect("d2h gate");
            for i in 0..total {
                let rel = (gate[i] - ref_gate[i]).abs() / ref_gate[i].abs().max(1e-6);
                assert!(rel < 1e-5, "laiath_gdn_gate mismatch at i={i} n_heads={n_heads} seq={seq}: got={} want={} rel={rel}", gate[i], ref_gate[i]);
            }

            // bf16 laiath_gdn_gate_bf16.
            let alpha_bf: Vec<u16> = alpha_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let ref_gate_bf: Vec<f32> = (0..total)
                .map(|i| {
                    let h = i % n_heads;
                    ssm_a[h] * softplus_ref(bf16_to_f32(alpha_bf[i]) + dt_bias[h])
                })
                .collect();
            let d_alpha_bf = gpu.alloc::<u16>(total).expect("alloc alpha bf16");
            let d_gate_bf = gpu.alloc::<u16>(total).expect("alloc gate bf16");
            d_alpha_bf.copy_from_host(&alpha_bf).expect("h2d alpha bf16");

            let rc = unsafe {
                ewq::laiath_gdn_gate_bf16(d_alpha_bf.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(), d_gate_bf.as_mut_ptr(), total as i32, n_heads as i32)
            };
            assert_eq!(rc, 0, "laiath_gdn_gate_bf16 rc={rc}");
            gpu.sync();
            let mut gate_bf = vec![0u16; total];
            d_gate_bf.copy_to_host(&mut gate_bf).expect("d2h gate bf16");
            for i in 0..total {
                let got = bf16_to_f32(gate_bf[i]);
                // bf16 has 7 explicit mantissa bits, so a single round-to-bf16 store
                // can introduce error up to half a ULP (~2^-9 relative); 8e-3 gives
                // ~4x headroom and stays valid across n_heads ratios, unlike a fixed
                // absolute tolerance which would need re-deriving per binade.
                let rel = (got - ref_gate_bf[i]).abs() / ref_gate_bf[i].abs().max(1e-6);
                assert!(rel < 8e-3, "laiath_gdn_gate_bf16 mismatch at i={i} n_heads={n_heads} seq={seq}: got={got} want={} rel={rel}", ref_gate_bf[i]);
            }

            // bf16 laiath_gdn_gate_sigmoid_bf16 (gate + independent beta-sigmoid, n=total).
            let beta_in_f32: Vec<f32> = (0..total).map(|_| rng.next_f32_uniform(-3.0, 3.0)).collect();
            let beta_in_bf: Vec<u16> = beta_in_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let ref_beta_out: Vec<f32> = beta_in_bf.iter().map(|&v| 1.0 / (1.0 + (-bf16_to_f32(v)).exp())).collect();

            let d_beta_in = gpu.alloc::<u16>(total).expect("alloc beta_in");
            let d_beta_out = gpu.alloc::<u16>(total).expect("alloc beta_out");
            let d_gate_bf2 = gpu.alloc::<u16>(total).expect("alloc gate bf16 (sigmoid variant)");
            d_beta_in.copy_from_host(&beta_in_bf).expect("h2d beta_in");

            let rc = unsafe {
                ewq::laiath_gdn_gate_sigmoid_bf16(
                    d_alpha_bf.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(), d_gate_bf2.as_mut_ptr(), total as i32,
                    d_beta_in.as_ptr(), d_beta_out.as_mut_ptr(), total as i32,
                    n_heads as i32,
                )
            };
            assert_eq!(rc, 0, "laiath_gdn_gate_sigmoid_bf16 rc={rc}");
            gpu.sync();

            let mut gate_bf2 = vec![0u16; total];
            let mut beta_out = vec![0u16; total];
            d_gate_bf2.copy_to_host(&mut gate_bf2).expect("d2h gate bf16 (sigmoid variant)");
            d_beta_out.copy_to_host(&mut beta_out).expect("d2h beta_out");

            for i in 0..total {
                let got = bf16_to_f32(gate_bf2[i]);
                let rel = (got - ref_gate_bf[i]).abs() / ref_gate_bf[i].abs().max(1e-6);
                assert!(rel < 8e-3, "laiath_gdn_gate_sigmoid_bf16 gate mismatch at i={i}: got={got} want={} rel={rel}", ref_gate_bf[i]);
                let got_beta = bf16_to_f32(beta_out[i]);
                let rel_beta = (got_beta - ref_beta_out[i]).abs() / ref_beta_out[i].abs().max(1e-6);
                assert!(rel_beta < 8e-3, "laiath_gdn_gate_sigmoid_bf16 beta mismatch at i={i}: got={got_beta} want={} rel={rel_beta}", ref_beta_out[i]);
            }
        }
    }
    println!("*** PASS: T4 gate kernels (f32/bf16/sigmoid-fused) with distinct per-head weights, n_heads in {{32,48}} ***");
}

// ---------------------------------------------------------------------------
// A4: multi-token variant `laiath_qkv_split_expand_bf16_m` (token-major,
// M tokens in one launch). Assertion classes 1+3 (tiling self-consistency +
// CPU-reference bitwise equality), matching the A3/A9 pattern in
// `test_token_major_split_expand_cpu_reference` above, extended with the `m`
// batching dimension.
// ---------------------------------------------------------------------------
const M_VALUES: [usize; 3] = [1, 4, 7];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qkv_split_expand_bf16_m_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let q_dim = n_qk * s_k;
        let qkv_dim = 2 * q_dim + n_v * s_k;
        let exp_dim = n_v * s_k;

        for &m in M_VALUES.iter() {
            let mut rng = Lcg(0x4A4_0001 ^ (n_v as u64) ^ ((m as u64) << 20));
            let qkv: Vec<u16> = (0..m * qkv_dim)
                .map(|_| {
                    let v = (rng.next_u32() & 0xFFFF) as u16;
                    if v == POISON_U16 { v ^ 1 } else { v }
                })
                .collect();

            // Per-token CPU reference, built from the existing token-major helper.
            let mut rq = vec![0u16; m * exp_dim];
            let mut rk = vec![0u16; m * exp_dim];
            let mut rv = vec![0u16; m * exp_dim];
            for t in 0..m {
                let (tq, tk, tv) = cpu_ref_token_u16(&qkv[t * qkv_dim..(t + 1) * qkv_dim], n_qk, n_v, s_k);
                rq[t * exp_dim..(t + 1) * exp_dim].copy_from_slice(&tq);
                rk[t * exp_dim..(t + 1) * exp_dim].copy_from_slice(&tk);
                rv[t * exp_dim..(t + 1) * exp_dim].copy_from_slice(&tv);
            }

            let d_qkv = gpu.alloc::<u16>(m * qkv_dim).expect("alloc qkv");
            d_qkv.copy_from_host(&qkv).expect("h2d qkv");
            let d_q = gpu.alloc::<u16>(m * exp_dim).expect("alloc q");
            let d_k = gpu.alloc::<u16>(m * exp_dim).expect("alloc k");
            let d_v = gpu.alloc::<u16>(m * exp_dim).expect("alloc v");
            d_q.copy_from_host(&poison_u16(m * exp_dim)).expect("h2d poison q");
            d_k.copy_from_host(&poison_u16(m * exp_dim)).expect("h2d poison k");
            d_v.copy_from_host(&poison_u16(m * exp_dim)).expect("h2d poison v");

            let rc = unsafe {
                ewq::laiath_qkv_split_expand_bf16_m(
                    d_qkv.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                    n_qk as i32, n_v as i32, s_k as i32, m as i32,
                )
            };
            assert_eq!(rc, 0, "laiath_qkv_split_expand_bf16_m rc={rc} at n_qk={n_qk} n_v={n_v} m={m}");
            gpu.sync();

            let mut q = vec![0u16; m * exp_dim];
            let mut k = vec![0u16; m * exp_dim];
            let mut v = vec![0u16; m * exp_dim];
            d_q.copy_to_host(&mut q).expect("d2h q");
            d_k.copy_to_host(&mut k).expect("d2h k");
            d_v.copy_to_host(&mut v).expect("d2h v");

            assert_no_poison_u16(&q, &format!("laiath_qkv_split_expand_bf16_m q_exp n_qk={n_qk} n_v={n_v} m={m}"));
            assert_no_poison_u16(&k, &format!("laiath_qkv_split_expand_bf16_m k_exp n_qk={n_qk} n_v={n_v} m={m}"));
            assert_no_poison_u16(&v, &format!("laiath_qkv_split_expand_bf16_m v n_qk={n_qk} n_v={n_v} m={m}"));
            assert_tiling_consistent_u16(&q, m, n_qk, n_v, s_k, &format!("laiath_qkv_split_expand_bf16_m q_exp n_qk={n_qk} n_v={n_v} m={m}"));
            assert_tiling_consistent_u16(&k, m, n_qk, n_v, s_k, &format!("laiath_qkv_split_expand_bf16_m k_exp n_qk={n_qk} n_v={n_v} m={m}"));
            assert_eq!(q, rq, "laiath_qkv_split_expand_bf16_m: q_exp mismatch (n_qk={n_qk} n_v={n_v} m={m})");
            assert_eq!(k, rk, "laiath_qkv_split_expand_bf16_m: k_exp mismatch (n_qk={n_qk} n_v={n_v} m={m})");
            assert_eq!(v, rv, "laiath_qkv_split_expand_bf16_m: v mismatch (n_qk={n_qk} n_v={n_v} m={m})");
        }
    }
    println!("*** PASS: A4 laiath_qkv_split_expand_bf16_m tiling + CPU-reference bitwise equality, all ratios, m in {{1,4,7}} ***");
}

// ---------------------------------------------------------------------------
// A6: `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n` — mega-fused
// conv1d+SiLU+split+expand+alpha-gate+beta-sigmoid, N independent sessions in
// one launch. Unlike A3/A4/A9 this kernel is NOT a pure copy (it runs
// softplus/sigmoid/exp transcendental math), so a bit-exact Rust CPU
// reference is not guaranteed to bitwise-match the SYCL device libm. This
// codebase's established pattern for exactly this class of kernel (see
// `gpu_gdn_batch_n_m_test.rs`, `gpu_conv1d_silu_batch_n_m_test.rs`) is GPU-vs-GPU
// bitwise equivalence: batch_n=N vs N sequential single-session (`m=1`)
// launches of the same underlying math. We additionally assert tiling
// self-consistency (class 1) on the q_exp/k_exp outputs, since the batched
// layout `[N, n_v_heads, s_k]` matches the `_seq` family's per-token layout.
// ---------------------------------------------------------------------------
const BATCH_NS: [usize; 2] = [1, 3];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_conv1d_silu_split_gate_sigmoid_bf16_batch_n_equivalence() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let q_dim = n_qk * s_k;
        let qkv_dim = 2 * q_dim + n_v * s_k;
        let exp_dim = n_v * s_k;
        let v_dim = n_v * s_k;

        let conv_weight: Vec<f32> = (0..qkv_dim * 4).map(|i| ((i as f32) * 0.0001).sin() * 0.1).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -((i as f32) * 0.01 + 0.5).abs()).collect();
        let dt_bias: Vec<f32> = (0..n_v).map(|i| (i as f32) * 0.001).collect();
        let d_conv_w = gpu.alloc::<f32>(qkv_dim * 4).expect("alloc conv_w");
        d_conv_w.copy_from_host(&conv_weight).expect("h2d conv_w");
        let d_ssm_a = gpu.alloc::<f32>(n_v).expect("alloc ssm_a");
        d_ssm_a.copy_from_host(&ssm_a).expect("h2d ssm_a");
        let d_dt_bias = gpu.alloc::<f32>(n_v).expect("alloc dt_bias");
        d_dt_bias.copy_from_host(&dt_bias).expect("h2d dt_bias");

        for &batch_n in BATCH_NS.iter() {
            let mut state = vec![0u16; batch_n * qkv_dim * 3];
            let mut input = vec![0u16; batch_n * qkv_dim];
            let mut alpha = vec![0u16; batch_n * n_v];
            let mut beta_in = vec![0u16; batch_n * n_v];
            for b in 0..batch_n {
                let seed = (b as f32 + 1.0) * 0.013;
                for c in 0..qkv_dim {
                    state[b * qkv_dim * 3 + c * 3 + 0] = f32_to_bf16((c as f32 * 0.0011 + seed).cos() * 0.3);
                    state[b * qkv_dim * 3 + c * 3 + 1] = f32_to_bf16((c as f32 * 0.0017 + seed).sin() * 0.3);
                    state[b * qkv_dim * 3 + c * 3 + 2] = f32_to_bf16((c as f32 * 0.0023 + seed).cos() * 0.2);
                    input[b * qkv_dim + c] = f32_to_bf16(((c as f32) * 0.001 + seed).sin() * 0.5);
                }
                for h in 0..n_v {
                    alpha[b * n_v + h] = f32_to_bf16(0.1 + seed + h as f32 * 0.001);
                    beta_in[b * n_v + h] = f32_to_bf16(0.2 - seed + h as f32 * 0.0007);
                }
            }

            // ----- Reference: N sequential single-session (m=1) calls. -----
            let mut ref_new_state = vec![0u16; batch_n * qkv_dim * 3];
            let mut ref_q = vec![0u16; batch_n * exp_dim];
            let mut ref_k = vec![0u16; batch_n * exp_dim];
            let mut ref_v = vec![0u16; batch_n * v_dim];
            let mut ref_gate = vec![0u16; batch_n * n_v];
            let mut ref_beta_out = vec![0u16; batch_n * n_v];
            for b in 0..batch_n {
                let d_state = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc state");
                d_state.copy_from_host(&state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("h2d state");
                let d_input = gpu.alloc::<u16>(qkv_dim).expect("alloc input");
                d_input.copy_from_host(&input[b * qkv_dim..(b + 1) * qkv_dim]).expect("h2d input");
                let d_new_state = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state");
                let d_q = gpu.alloc::<u16>(exp_dim).expect("alloc q");
                let d_k = gpu.alloc::<u16>(exp_dim).expect("alloc k");
                let d_v = gpu.alloc::<u16>(v_dim).expect("alloc v");
                let d_alpha = gpu.alloc::<u16>(n_v).expect("alloc alpha");
                d_alpha.copy_from_host(&alpha[b * n_v..(b + 1) * n_v]).expect("h2d alpha");
                let d_gate = gpu.alloc::<u16>(n_v).expect("alloc gate");
                let d_beta_in = gpu.alloc::<u16>(n_v).expect("alloc beta_in");
                d_beta_in.copy_from_host(&beta_in[b * n_v..(b + 1) * n_v]).expect("h2d beta_in");
                let d_beta_out = gpu.alloc::<u16>(n_v).expect("alloc beta_out");

                let rc = unsafe {
                    ewq::laiath_conv1d_silu_split_gate_sigmoid_bf16(
                        d_state.as_ptr(), d_input.as_ptr(), d_conv_w.as_ptr(),
                        d_new_state.as_mut_ptr(),
                        d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                        d_alpha.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
                        d_gate.as_mut_ptr(),
                        d_beta_in.as_ptr(), d_beta_out.as_mut_ptr(),
                        n_qk as i32, n_v as i32, s_k as i32,
                    )
                };
                assert_eq!(rc, 0, "ref single-session mega-fuse rc={rc} at b={b} n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
                gpu.sync();

                d_new_state.copy_to_host(&mut ref_new_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("d2h new_state");
                d_q.copy_to_host(&mut ref_q[b * exp_dim..(b + 1) * exp_dim]).expect("d2h q");
                d_k.copy_to_host(&mut ref_k[b * exp_dim..(b + 1) * exp_dim]).expect("d2h k");
                d_v.copy_to_host(&mut ref_v[b * v_dim..(b + 1) * v_dim]).expect("d2h v");
                d_gate.copy_to_host(&mut ref_gate[b * n_v..(b + 1) * n_v]).expect("d2h gate");
                d_beta_out.copy_to_host(&mut ref_beta_out[b * n_v..(b + 1) * n_v]).expect("d2h beta_out");
            }

            // ----- Test: ONE batch_n call. -----
            let d_state_per_session: Vec<_> = (0..batch_n)
                .map(|b| {
                    let buf = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc state per session");
                    buf.copy_from_host(&state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("h2d state per session");
                    buf
                })
                .collect();
            let d_new_state_per_session: Vec<_> = (0..batch_n)
                .map(|_| gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state per session"))
                .collect();
            let state_ptrs: Vec<u64> = d_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
            let new_state_ptrs: Vec<u64> = d_new_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
            let d_state_ptrs = gpu.alloc::<u64>(batch_n).expect("alloc state_ptrs");
            d_state_ptrs.copy_from_host(&state_ptrs).expect("h2d state_ptrs");
            let d_new_state_ptrs = gpu.alloc::<u64>(batch_n).expect("alloc new_state_ptrs");
            d_new_state_ptrs.copy_from_host(&new_state_ptrs).expect("h2d new_state_ptrs");

            let d_input_all = gpu.alloc::<u16>(batch_n * qkv_dim).expect("alloc input_all");
            d_input_all.copy_from_host(&input).expect("h2d input_all");
            let d_alpha_all = gpu.alloc::<u16>(batch_n * n_v).expect("alloc alpha_all");
            d_alpha_all.copy_from_host(&alpha).expect("h2d alpha_all");
            let d_beta_in_all = gpu.alloc::<u16>(batch_n * n_v).expect("alloc beta_in_all");
            d_beta_in_all.copy_from_host(&beta_in).expect("h2d beta_in_all");

            let d_q_all = gpu.alloc::<u16>(batch_n * exp_dim).expect("alloc q_all");
            let d_k_all = gpu.alloc::<u16>(batch_n * exp_dim).expect("alloc k_all");
            let d_v_all = gpu.alloc::<u16>(batch_n * v_dim).expect("alloc v_all");
            let d_gate_all = gpu.alloc::<u16>(batch_n * n_v).expect("alloc gate_all");
            let d_beta_out_all = gpu.alloc::<u16>(batch_n * n_v).expect("alloc beta_out_all");

            let rc = unsafe {
                ewq::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
                    d_state_ptrs.as_ptr() as *const *const u16,
                    d_input_all.as_ptr(), d_conv_w.as_ptr(),
                    d_new_state_ptrs.as_ptr() as *const *mut u16,
                    d_q_all.as_mut_ptr(), d_k_all.as_mut_ptr(), d_v_all.as_mut_ptr(),
                    d_alpha_all.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
                    d_gate_all.as_mut_ptr(),
                    d_beta_in_all.as_ptr(), d_beta_out_all.as_mut_ptr(),
                    n_qk as i32, n_v as i32, s_k as i32, batch_n as i32,
                )
            };
            assert_eq!(rc, 0, "laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n rc={rc} at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            gpu.sync();

            let mut batch_new_state = vec![0u16; batch_n * qkv_dim * 3];
            for b in 0..batch_n {
                d_new_state_per_session[b].copy_to_host(&mut batch_new_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("d2h new_state");
            }
            let mut batch_q = vec![0u16; batch_n * exp_dim];
            let mut batch_k = vec![0u16; batch_n * exp_dim];
            let mut batch_v = vec![0u16; batch_n * v_dim];
            let mut batch_gate = vec![0u16; batch_n * n_v];
            let mut batch_beta_out = vec![0u16; batch_n * n_v];
            d_q_all.copy_to_host(&mut batch_q).expect("d2h q_all");
            d_k_all.copy_to_host(&mut batch_k).expect("d2h k_all");
            d_v_all.copy_to_host(&mut batch_v).expect("d2h v_all");
            d_gate_all.copy_to_host(&mut batch_gate).expect("d2h gate_all");
            d_beta_out_all.copy_to_host(&mut batch_beta_out).expect("d2h beta_out_all");

            assert_tiling_consistent_u16(&batch_q, batch_n, n_qk, n_v, s_k, &format!("A6 q_exp n_qk={n_qk} n_v={n_v} batch_n={batch_n}"));
            assert_tiling_consistent_u16(&batch_k, batch_n, n_qk, n_v, s_k, &format!("A6 k_exp n_qk={n_qk} n_v={n_v} batch_n={batch_n}"));

            assert_eq!(batch_new_state, ref_new_state, "A6 new_state diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            assert_eq!(batch_q, ref_q, "A6 q_exp diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            assert_eq!(batch_k, ref_k, "A6 k_exp diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            assert_eq!(batch_v, ref_v, "A6 v diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            assert_eq!(batch_gate, ref_gate, "A6 gate_out diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
            assert_eq!(batch_beta_out, ref_beta_out, "A6 beta_out diverges from sequential reference at n_qk={n_qk} n_v={n_v} batch_n={batch_n}");
        }
    }
    println!("*** PASS: A6 laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n tiling + sequential-equivalence, all ratios, batch_n in {{1,3}} ***");
}

// ---------------------------------------------------------------------------
// A8: `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify` —
// batch_n + heterogeneous per-session multi-M variant of A6, additionally
// emitting per-token conv-state snapshots (`state_per_tok_ptrs`) for MTP
// rollback. Same rationale as A6 (transcendental math -> GPU-vs-GPU
// sequential-equivalence rather than a bit-exact CPU reference), matching
// this codebase's `gpu_conv1d_silu_batch_n_m_test.rs` precedent for the
// sibling `_batch_n_m` (non-verify) kernel. Reference is per-session calls of
// the single-session `_verify_m` kernel with `m = seq_q[b]`.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify_equivalence() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Per design-doc §9 test matrix: batch_n=1,seq_q=[1] and batch_n=3,seq_q=[1,2,5].
    let seq_q_cases: [&[usize]; 2] = [&[1], &[1, 2, 5]];

    for &(n_qk, n_v, s_k) in GEOMETRIES.iter() {
        let q_dim = n_qk * s_k;
        let qkv_dim = 2 * q_dim + n_v * s_k;
        let exp_dim = n_v * s_k;
        let v_dim = n_v * s_k;

        let conv_weight: Vec<f32> = (0..qkv_dim * 4).map(|i| ((i as f32) * 0.0001).sin() * 0.1).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -((i as f32) * 0.01 + 0.5).abs()).collect();
        let dt_bias: Vec<f32> = (0..n_v).map(|i| (i as f32) * 0.001).collect();
        let d_conv_w = gpu.alloc::<f32>(qkv_dim * 4).expect("alloc conv_w");
        d_conv_w.copy_from_host(&conv_weight).expect("h2d conv_w");
        let d_ssm_a = gpu.alloc::<f32>(n_v).expect("alloc ssm_a");
        d_ssm_a.copy_from_host(&ssm_a).expect("h2d ssm_a");
        let d_dt_bias = gpu.alloc::<f32>(n_v).expect("alloc dt_bias");
        d_dt_bias.copy_from_host(&dt_bias).expect("h2d dt_bias");

        for &seq_q in seq_q_cases.iter() {
            let batch_n = seq_q.len();
            let m_total: usize = seq_q.iter().sum();
            let mut cumsum = vec![0i32; batch_n + 1];
            for b in 0..batch_n { cumsum[b + 1] = cumsum[b] + seq_q[b] as i32; }
            let seq_q_i32: Vec<i32> = seq_q.iter().map(|&s| s as i32).collect();

            let mut init_state = vec![0u16; batch_n * qkv_dim * 3];
            let mut input = vec![0u16; m_total * qkv_dim];
            let mut alpha = vec![0u16; m_total * n_v];
            let mut beta_in = vec![0u16; m_total * n_v];
            for b in 0..batch_n {
                let seed = (b as f32 + 1.0) * 0.013;
                for c in 0..qkv_dim {
                    init_state[b * qkv_dim * 3 + c * 3 + 0] = f32_to_bf16((c as f32 * 0.0011 + seed).cos() * 0.3);
                    init_state[b * qkv_dim * 3 + c * 3 + 1] = f32_to_bf16((c as f32 * 0.0017 + seed).sin() * 0.3);
                    init_state[b * qkv_dim * 3 + c * 3 + 2] = f32_to_bf16((c as f32 * 0.0023 + seed).cos() * 0.2);
                }
                let t_off = cumsum[b] as usize;
                for t_local in 0..seq_q[b] {
                    let t = t_off + t_local;
                    for c in 0..qkv_dim {
                        input[t * qkv_dim + c] = f32_to_bf16(((c as f32) * 0.001 + seed + t_local as f32 * 0.07).sin() * 0.5);
                    }
                    for h in 0..n_v {
                        alpha[t * n_v + h] = f32_to_bf16(0.1 + seed + h as f32 * 0.001);
                        beta_in[t * n_v + h] = f32_to_bf16(0.2 - seed + h as f32 * 0.0007);
                    }
                }
            }

            // ----- Reference: per-session single-session `_verify_m` call with m=seq_q[b]. -----
            let mut ref_new_state = vec![0u16; batch_n * qkv_dim * 3];
            let mut ref_state_per_tok = vec![0u16; m_total * qkv_dim * 3];
            let mut ref_q = vec![0u16; m_total * exp_dim];
            let mut ref_k = vec![0u16; m_total * exp_dim];
            let mut ref_v = vec![0u16; m_total * v_dim];
            let mut ref_gate = vec![0u16; m_total * n_v];
            let mut ref_beta_out = vec![0u16; m_total * n_v];

            for b in 0..batch_n {
                let m_b = seq_q[b];
                let t_off = cumsum[b] as usize;

                let d_state = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc state");
                d_state.copy_from_host(&init_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("h2d state");
                let d_input = gpu.alloc::<u16>(m_b * qkv_dim).expect("alloc input");
                d_input.copy_from_host(&input[t_off * qkv_dim..(t_off + m_b) * qkv_dim]).expect("h2d input");
                let d_new_state = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state");
                let d_state_per_tok = gpu.alloc::<u16>(m_b * qkv_dim * 3).expect("alloc state_per_tok");
                let d_q = gpu.alloc::<u16>(m_b * exp_dim).expect("alloc q");
                let d_k = gpu.alloc::<u16>(m_b * exp_dim).expect("alloc k");
                let d_v = gpu.alloc::<u16>(m_b * v_dim).expect("alloc v");
                let d_alpha = gpu.alloc::<u16>(m_b * n_v).expect("alloc alpha");
                d_alpha.copy_from_host(&alpha[t_off * n_v..(t_off + m_b) * n_v]).expect("h2d alpha");
                let d_gate = gpu.alloc::<u16>(m_b * n_v).expect("alloc gate");
                let d_beta_in = gpu.alloc::<u16>(m_b * n_v).expect("alloc beta_in");
                d_beta_in.copy_from_host(&beta_in[t_off * n_v..(t_off + m_b) * n_v]).expect("h2d beta_in");
                let d_beta_out = gpu.alloc::<u16>(m_b * n_v).expect("alloc beta_out");

                let rc = unsafe {
                    ewq::laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
                        d_state.as_ptr(), d_input.as_ptr(), d_conv_w.as_ptr(),
                        d_new_state.as_mut_ptr(), d_state_per_tok.as_mut_ptr(),
                        d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                        d_alpha.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
                        d_gate.as_mut_ptr(),
                        d_beta_in.as_ptr(), d_beta_out.as_mut_ptr(),
                        n_qk as i32, n_v as i32, s_k as i32, m_b as i32,
                    )
                };
                assert_eq!(rc, 0, "ref _verify_m rc={rc} at b={b} n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
                gpu.sync();

                d_new_state.copy_to_host(&mut ref_new_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("d2h new_state");
                d_state_per_tok.copy_to_host(&mut ref_state_per_tok[t_off * qkv_dim * 3..(t_off + m_b) * qkv_dim * 3]).expect("d2h state_per_tok");
                d_q.copy_to_host(&mut ref_q[t_off * exp_dim..(t_off + m_b) * exp_dim]).expect("d2h q");
                d_k.copy_to_host(&mut ref_k[t_off * exp_dim..(t_off + m_b) * exp_dim]).expect("d2h k");
                d_v.copy_to_host(&mut ref_v[t_off * v_dim..(t_off + m_b) * v_dim]).expect("d2h v");
                d_gate.copy_to_host(&mut ref_gate[t_off * n_v..(t_off + m_b) * n_v]).expect("d2h gate");
                d_beta_out.copy_to_host(&mut ref_beta_out[t_off * n_v..(t_off + m_b) * n_v]).expect("d2h beta_out");
            }

            // ----- Test: ONE batch_n_m_verify call. -----
            let d_init_state_per_session: Vec<_> = (0..batch_n)
                .map(|b| {
                    let buf = gpu.alloc::<u16>(qkv_dim * 3).expect("alloc init_state per session");
                    buf.copy_from_host(&init_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("h2d init_state per session");
                    buf
                })
                .collect();
            let d_new_state_per_session: Vec<_> = (0..batch_n)
                .map(|_| gpu.alloc::<u16>(qkv_dim * 3).expect("alloc new_state per session"))
                .collect();
            let d_state_per_tok_per_session: Vec<_> = (0..batch_n)
                .map(|b| gpu.alloc::<u16>(seq_q[b] * qkv_dim * 3).expect("alloc state_per_tok per session"))
                .collect();

            let init_ptrs: Vec<u64> = d_init_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
            let new_ptrs: Vec<u64> = d_new_state_per_session.iter().map(|b| b.as_ptr() as u64).collect();
            let per_tok_ptrs: Vec<u64> = d_state_per_tok_per_session.iter().map(|b| b.as_ptr() as u64).collect();
            let d_init_ptrs = gpu.alloc::<u64>(batch_n).expect("alloc init_ptrs");
            d_init_ptrs.copy_from_host(&init_ptrs).expect("h2d init_ptrs");
            let d_new_ptrs = gpu.alloc::<u64>(batch_n).expect("alloc new_ptrs");
            d_new_ptrs.copy_from_host(&new_ptrs).expect("h2d new_ptrs");
            let d_per_tok_ptrs = gpu.alloc::<u64>(batch_n).expect("alloc per_tok_ptrs");
            d_per_tok_ptrs.copy_from_host(&per_tok_ptrs).expect("h2d per_tok_ptrs");

            let d_input_all = gpu.alloc::<u16>(m_total * qkv_dim).expect("alloc input_all");
            d_input_all.copy_from_host(&input).expect("h2d input_all");
            let d_alpha_all = gpu.alloc::<u16>(m_total * n_v).expect("alloc alpha_all");
            d_alpha_all.copy_from_host(&alpha).expect("h2d alpha_all");
            let d_beta_in_all = gpu.alloc::<u16>(m_total * n_v).expect("alloc beta_in_all");
            d_beta_in_all.copy_from_host(&beta_in).expect("h2d beta_in_all");

            let d_q_all = gpu.alloc::<u16>(m_total * exp_dim).expect("alloc q_all");
            let d_k_all = gpu.alloc::<u16>(m_total * exp_dim).expect("alloc k_all");
            let d_v_all = gpu.alloc::<u16>(m_total * v_dim).expect("alloc v_all");
            let d_gate_all = gpu.alloc::<u16>(m_total * n_v).expect("alloc gate_all");
            let d_beta_out_all = gpu.alloc::<u16>(m_total * n_v).expect("alloc beta_out_all");
            let d_seq_q = gpu.alloc::<i32>(batch_n).expect("alloc seq_q");
            d_seq_q.copy_from_host(&seq_q_i32).expect("h2d seq_q");
            let d_cumsum = gpu.alloc::<i32>(batch_n + 1).expect("alloc cumsum");
            d_cumsum.copy_from_host(&cumsum).expect("h2d cumsum");

            let rc = unsafe {
                ewq::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
                    d_init_ptrs.as_ptr() as *const *const u16,
                    d_input_all.as_ptr(), d_conv_w.as_ptr(),
                    d_new_ptrs.as_ptr() as *const *mut u16,
                    d_per_tok_ptrs.as_ptr() as *const *mut u16,
                    d_q_all.as_mut_ptr(), d_k_all.as_mut_ptr(), d_v_all.as_mut_ptr(),
                    d_alpha_all.as_ptr(), d_ssm_a.as_ptr(), d_dt_bias.as_ptr(),
                    d_gate_all.as_mut_ptr(),
                    d_beta_in_all.as_ptr(), d_beta_out_all.as_mut_ptr(),
                    d_seq_q.as_ptr(), d_cumsum.as_ptr(),
                    n_qk as i32, n_v as i32, s_k as i32, batch_n as i32,
                )
            };
            assert_eq!(rc, 0, "laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify rc={rc} at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            gpu.sync();

            let mut batch_new_state = vec![0u16; batch_n * qkv_dim * 3];
            for b in 0..batch_n {
                d_new_state_per_session[b].copy_to_host(&mut batch_new_state[b * qkv_dim * 3..(b + 1) * qkv_dim * 3]).expect("d2h new_state");
            }
            let mut batch_state_per_tok = vec![0u16; m_total * qkv_dim * 3];
            for b in 0..batch_n {
                let t_off = cumsum[b] as usize;
                let m_b = seq_q[b];
                d_state_per_tok_per_session[b].copy_to_host(&mut batch_state_per_tok[t_off * qkv_dim * 3..(t_off + m_b) * qkv_dim * 3]).expect("d2h state_per_tok");
            }
            let mut batch_q = vec![0u16; m_total * exp_dim];
            let mut batch_k = vec![0u16; m_total * exp_dim];
            let mut batch_v = vec![0u16; m_total * v_dim];
            let mut batch_gate = vec![0u16; m_total * n_v];
            let mut batch_beta_out = vec![0u16; m_total * n_v];
            d_q_all.copy_to_host(&mut batch_q).expect("d2h q_all");
            d_k_all.copy_to_host(&mut batch_k).expect("d2h k_all");
            d_v_all.copy_to_host(&mut batch_v).expect("d2h v_all");
            d_gate_all.copy_to_host(&mut batch_gate).expect("d2h gate_all");
            d_beta_out_all.copy_to_host(&mut batch_beta_out).expect("d2h beta_out_all");

            assert_tiling_consistent_u16(&batch_q, m_total, n_qk, n_v, s_k, &format!("A8 q_exp n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}"));
            assert_tiling_consistent_u16(&batch_k, m_total, n_qk, n_v, s_k, &format!("A8 k_exp n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}"));

            assert_eq!(batch_new_state, ref_new_state, "A8 new_state diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_state_per_tok, ref_state_per_tok, "A8 state_per_tok diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_q, ref_q, "A8 q_exp diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_k, ref_k, "A8 k_exp diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_v, ref_v, "A8 v diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_gate, ref_gate, "A8 gate_out diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
            assert_eq!(batch_beta_out, ref_beta_out, "A8 beta_out diverges from sequential reference at n_qk={n_qk} n_v={n_v} seq_q={seq_q:?}");
        }
    }
    println!("*** PASS: A8 laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify tiling + sequential-equivalence, all ratios, batch_n in {{1,3}} ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
